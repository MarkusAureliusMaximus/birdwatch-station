// Kinect v2 grabber — shared-memory RGBX double buffer (primary) + optional debug JPEG.
// Goal: approach 30 FPS @ 1080p without JPEG-in-the-hot-path.
//
// Usage:
//   kinect_grabber --out DIR [--fps 30] [--quality 85] [--pipeline gl|cpu]
//                  [--mode color|ir|both] [--shm 1] [--jpeg 0|1] [--depth 0|1] [--max-frames N]

#include "kinect_shm.h"
#include "kinect_depth_shm.h"

#include <libfreenect2/libfreenect2.hpp>
#include <libfreenect2/frame_listener_impl.h>
#include <libfreenect2/packet_pipeline.h>
#include <libfreenect2/logger.h>
#include <libfreenect2/registration.h>
#include <turbojpeg.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>

static void usage(const char* argv0) {
  std::cerr
    << "Usage: " << argv0
    << " --out DIR [--fps 30] [--quality 85] [--pipeline gl|cpu]\n"
    << "        [--mode color|ir|both] [--shm 1] [--jpeg 0|1] [--depth 0|1] [--max-frames N]\n";
}

static bool write_jpeg_file(const char* path, const unsigned char* data, unsigned long size) {
  FILE* f = fopen(path, "wb");
  if (!f) return false;
  size_t n = fwrite(data, 1, size, f);
  fclose(f);
  return n == size;
}

static bool compress_rgbx_file(
    tjhandle tj, const unsigned char* rgbx, int w, int h, int quality, const std::string& path
) {
  unsigned char* jpegBuf = nullptr;
  unsigned long jpegSize = 0;
  int rc = tjCompress2(
      tj, rgbx, w, 0, h, TJPF_RGBX, &jpegBuf, &jpegSize, TJSAMP_420, quality, TJFLAG_FASTDCT
  );
  if (rc != 0 || !jpegBuf) {
    if (jpegBuf) tjFree(jpegBuf);
    return false;
  }
  bool ok = write_jpeg_file(path.c_str(), jpegBuf, jpegSize);
  tjFree(jpegBuf);
  return ok;
}

struct ShmWriter {
  int fd = -1;
  void* mem = MAP_FAILED;
  BwkHeader* hdr = nullptr;
  uint8_t* slot0 = nullptr;
  uint8_t* slot1 = nullptr;
  bool ok = false;

  bool open_create() {
    fd = shm_open(BWK_SHM_NAME, O_CREAT | O_RDWR, 0666);
    if (fd < 0) {
      perror("shm_open");
      return false;
    }
    if (ftruncate(fd, static_cast<off_t>(BWK_SHM_BYTES)) != 0) {
      perror("ftruncate");
      return false;
    }
    mem = mmap(nullptr, BWK_SHM_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mem == MAP_FAILED) {
      perror("mmap");
      return false;
    }
    // Touch pages so first frames don't page-fault mid-stream
    std::memset(mem, 0, BWK_SHM_BYTES);
    hdr = reinterpret_cast<BwkHeader*>(mem);
    slot0 = reinterpret_cast<uint8_t*>(mem) + BWK_HEADER_SIZE;
    slot1 = slot0 + BWK_SLOT_BYTES;
    hdr->magic = BWK_MAGIC;
    hdr->version = BWK_VERSION;
    hdr->writer_pid = static_cast<uint32_t>(getpid());
    ok = true;
    std::cerr << "shm open " << BWK_SHM_NAME << " size=" << BWK_SHM_BYTES << "\n";
    return true;
  }

  void publish(const uint8_t* src, uint32_t w, uint32_t h, uint32_t format, double ts) {
    if (!ok || !src) return;
    if (w > BWK_MAX_W || h > BWK_MAX_H) return;
    const uint32_t stride = w * BWK_BPP;
    const size_t bytes = static_cast<size_t>(stride) * h;
    // Write into the inactive slot
    uint32_t next = 1u - (hdr->active_slot & 1u);
    uint8_t* dst = (next == 0) ? slot0 : slot1;
    std::memcpy(dst, src, bytes);
    // Publish
    hdr->width = w;
    hdr->height = h;
    hdr->stride = stride;
    hdr->format = format;
    hdr->timestamp = ts;
    hdr->active_slot = next;
    // seq last so readers that see new seq see complete header+pixels
    __sync_synchronize();
    hdr->frame_seq = hdr->frame_seq + 1;
    __sync_synchronize();
  }

  void close() {
    if (mem != MAP_FAILED) {
      munmap(mem, BWK_SHM_BYTES);
      mem = MAP_FAILED;
    }
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
    // Keep shm object for next run (Python may still be attached)
    ok = false;
  }
};

struct DepthShmWriter {
  int fd = -1;
  void* mem = MAP_FAILED;
  BwkDepthHeader* hdr = nullptr;
  uint16_t* native = nullptr;
  uint16_t* aligned = nullptr;
  bool ok = false;

  bool open_create() {
    fd = shm_open(BWK_DEPTH_SHM_NAME, O_CREAT | O_RDWR, 0666);
    if (fd < 0) {
      perror("shm_open depth");
      return false;
    }
    if (ftruncate(fd, static_cast<off_t>(BWK_DEPTH_SHM_BYTES)) != 0) {
      perror("ftruncate depth");
      return false;
    }
    mem = mmap(nullptr, BWK_DEPTH_SHM_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mem == MAP_FAILED) {
      perror("mmap depth");
      return false;
    }
    std::memset(mem, 0, BWK_DEPTH_SHM_BYTES);
    hdr = reinterpret_cast<BwkDepthHeader*>(mem);
    native = reinterpret_cast<uint16_t*>(
        reinterpret_cast<uint8_t*>(mem) + BWK_DEPTH_HEADER);
    aligned = native + (BWK_DEPTH_NW * BWK_DEPTH_NH);
    hdr->magic = BWK_DEPTH_MAGIC;
    hdr->version = BWK_DEPTH_VERSION;
    hdr->native_w = BWK_DEPTH_NW;
    hdr->native_h = BWK_DEPTH_NH;
    hdr->aligned_w = BWK_DEPTH_AW;
    hdr->aligned_h = BWK_DEPTH_AH;
    hdr->writer_pid = static_cast<uint32_t>(getpid());
    ok = true;
    std::cerr << "depth shm open " << BWK_DEPTH_SHM_NAME
              << " size=" << BWK_DEPTH_SHM_BYTES << "\n";
    return true;
  }

  void publish(const float* src, int w, int h, double ts,
               libfreenect2::Registration* reg, bool do_align) {
    if (!ok || !src || w <= 0 || h <= 0) return;
    const int nw = std::min(w, static_cast<int>(BWK_DEPTH_NW));
    const int nh = std::min(h, static_cast<int>(BWK_DEPTH_NH));
    for (int i = 0; i < nw * nh; ++i) {
      float z = src[i];
      native[i] = (z > 1.f && z < 8000.f) ? static_cast<uint16_t>(z) : 0;
    }
    uint32_t flags = 0;
    if (do_align && reg != nullptr) {
      std::memset(aligned, 0, BWK_DEPTH_ALIGN_BYTES);
      // Subsample 2x — hummingbird at 1 m is still tens of aligned pixels
      for (int y = 0; y < nh; y += 2) {
        for (int x = 0; x < nw; x += 2) {
          float z = src[y * w + x];
          if (z < 400.f || z > 4500.f) continue;
          float cx = 0.f, cy = 0.f;
          reg->apply(x, y, z, cx, cy);
          const int ax = static_cast<int>(cx * (static_cast<float>(BWK_DEPTH_AW) / 1920.f) + 0.5f);
          const int ay = static_cast<int>(cy * (static_cast<float>(BWK_DEPTH_AH) / 1080.f) + 0.5f);
          if (ax < 0 || ay < 0 || ax >= static_cast<int>(BWK_DEPTH_AW) ||
              ay >= static_cast<int>(BWK_DEPTH_AH)) {
            continue;
          }
          uint16_t mm = static_cast<uint16_t>(z);
          uint16_t& slot = aligned[ay * BWK_DEPTH_AW + ax];
          if (slot == 0 || mm < slot) slot = mm;
        }
      }
      flags = 1u;
    }
    hdr->native_w = static_cast<uint32_t>(nw);
    hdr->native_h = static_cast<uint32_t>(nh);
    hdr->timestamp = ts;
    hdr->flags = flags;
    __sync_synchronize();
    hdr->frame_seq = hdr->frame_seq + 1;
    __sync_synchronize();
  }

  void close() {
    if (mem != MAP_FAILED) {
      munmap(mem, BWK_DEPTH_SHM_BYTES);
      mem = MAP_FAILED;
    }
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
    ok = false;
  }
};

// Fast IR → RGBX gray. EMA range (not full-frame min/max each frame) for ~30 fps CPU.
static void ir_float_to_rgbx(const float* src, int w, int h, uint8_t* dst) {
  static float ema_lo = 0.f;
  static float ema_hi = 4000.f;
  float lo = 1e9f, hi = 0.f;
  const int n = w * h;
  // Coarse sample for range (~2k samples)
  const int step = std::max(8, n / 2000);
  for (int i = 0; i < n; i += step) {
    float v = src[i];
    if (v > 1.f) {
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }
  if (!(hi > lo + 1.f)) {
    lo = ema_lo;
    hi = ema_hi;
  } else {
    // Slow EMA so outdoor IR doesn't thrash contrast every frame
    ema_lo = 0.92f * ema_lo + 0.08f * lo;
    ema_hi = 0.92f * ema_hi + 0.08f * hi;
    lo = ema_lo;
    hi = ema_hi;
  }
  if (!(hi > lo + 1.f)) {
    lo = 0.f;
    hi = 4000.f;
  }
  const float inv = 255.f / (hi - lo + 1e-3f);
  for (int i = 0; i < n; ++i) {
    float nrm = (src[i] - lo) * inv;
    if (nrm < 0.f) nrm = 0.f;
    if (nrm > 255.f) nrm = 255.f;
    unsigned char g = static_cast<unsigned char>(nrm);
    // Write gray once, copy G/B — slightly cheaper than 3 stores of same expr
    dst[i * 4 + 0] = g;
    dst[i * 4 + 1] = g;
    dst[i * 4 + 2] = g;
    dst[i * 4 + 3] = 255;
  }
}

int main(int argc, char** argv) {
  std::string out_dir = "data/live";
  int target_fps = 30;
  int quality = 85;
  std::string pipeline = "gl";
  std::string mode = "color";
  int max_frames = -1;
  int use_shm = 1;
  int write_jpeg = 0; // debug only; off by default for max FPS
  int use_depth = 0;  // color-mode depth publish (IR mode already has Depth)

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&](const char* name) -> const char* {
      if (i + 1 >= argc) { std::cerr << "missing " << name << "\n"; std::exit(2); }
      return argv[++i];
    };
    if (a == "--out") out_dir = need("--out");
    else if (a == "--fps") target_fps = std::atoi(need("--fps"));
    else if (a == "--quality") quality = std::atoi(need("--quality"));
    else if (a == "--pipeline") pipeline = need("--pipeline");
    else if (a == "--mode") mode = need("--mode");
    else if (a == "--max-frames") max_frames = std::atoi(need("--max-frames"));
    else if (a == "--shm") use_shm = std::atoi(need("--shm"));
    else if (a == "--jpeg") write_jpeg = std::atoi(need("--jpeg"));
    else if (a == "--depth") use_depth = std::atoi(need("--depth"));
    else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
    else { std::cerr << "unknown " << a << "\n"; usage(argv[0]); return 2; }
  }

  const bool want_color = (mode == "color" || mode == "both");
  const bool want_ir = (mode == "ir" || mode == "both");
  const bool want_depth = (use_depth != 0) || want_ir;
  if (!want_color && !want_ir) {
    std::cerr << "mode must be color|ir|both\n";
    return 2;
  }

  tjhandle tj = nullptr;
  if (write_jpeg) {
    tj = tjInitCompress();
    if (!tj) {
      std::cerr << "tjInitCompress failed\n";
      return 1;
    }
  }

  ShmWriter shm;
  if (use_shm && !shm.open_create()) {
    std::cerr << "shared memory failed; abort (pass --shm 0 only if using jpeg)\n";
    if (!write_jpeg) return 1;
  }

  libfreenect2::setGlobalLogger(libfreenect2::createConsoleLogger(libfreenect2::Logger::Warning));
  libfreenect2::Freenect2 freenect2;
  if (freenect2.enumerateDevices() == 0) {
    std::cerr << "No Kinect v2\n";
    return 1;
  }
  std::string serial = freenect2.getDefaultDeviceSerialNumber();

  libfreenect2::PacketPipeline* pipe =
      (pipeline == "gl")
          ? static_cast<libfreenect2::PacketPipeline*>(new libfreenect2::OpenGLPacketPipeline())
          : static_cast<libfreenect2::PacketPipeline*>(new libfreenect2::CpuPacketPipeline());

  libfreenect2::Freenect2Device* dev = freenect2.openDevice(serial, pipe);
  if (!dev) {
    std::cerr << "Failed to open Kinect\n";
    return 1;
  }

  int types = 0;
  if (want_color) types |= libfreenect2::Frame::Color;
  // Ir+Depth are one USB stream. Requesting Depth without Ir segfaults the
  // OpenGL packet pipeline (null IR target). Always pair them.
  if (want_ir || want_depth) types |= libfreenect2::Frame::Ir | libfreenect2::Frame::Depth;

  libfreenect2::SyncMultiFrameListener listener(types);
  libfreenect2::FrameMap frames;
  if (want_color) dev->setColorFrameListener(&listener);
  if (want_ir || want_depth) dev->setIrAndDepthFrameListener(&listener);

  if (!dev->start()) {
    std::cerr << "Failed to start Kinect\n";
    dev->close();
    return 1;
  }

  std::cerr << "Kinect grabber serial=" << dev->getSerialNumber()
            << " fw=" << dev->getFirmwareVersion()
            << " out=" << out_dir
            << " fps=" << target_fps
            << " mode=" << mode
            << " pipeline=" << pipeline
            << " shm=" << use_shm
            << " jpeg=" << write_jpeg
            << " depth=" << (want_depth ? 1 : 0)
            << "\n";

  DepthShmWriter depth_shm;
  libfreenect2::Registration* registration = nullptr;
  if (want_depth && use_shm) {
    if (!depth_shm.open_create()) {
      std::cerr << "depth shm failed — continuing without depth publish\n";
    }
  }
  // OpenGL packet pipeline segfaults if we even *enable* the depth stream
  // (same class of bug as IR-only + GL). Registration::apply also faults on GL.
  // CPU + Color + Depth is stable. Skip registration — Python FOV-maps native
  // 512x424 into the color frame (keeps CPU nearer 10+ fps).
  if (want_depth) {
    std::cerr << "depth native 512x424 (pipeline=" << pipeline
              << ", color-align=approx in python)\n";
  }

  std::string tmp_color = out_dir + "/.frame.jpg.tmp";
  std::string final_color = out_dir + "/frame.jpg";
  {
    FILE* f = fopen((out_dir + "/stream_mode.txt").c_str(), "w");
    if (f) {
      fprintf(f, "%s shm=%d jpeg=%d\n", mode.c_str(), use_shm, write_jpeg);
      fclose(f);
    }
  }

  // IR scratch (max depth IR size 512x424)
  std::vector<uint8_t> ir_rgbx(512 * 424 * 4);

  // fps<=0 or >=30: publish every sensor frame (Kinect color is ~30 Hz).
  // Lower fps: optional throttle for light loads.
  const bool unlimited = (target_fps <= 0 || target_fps >= 30);
  const double min_dt = unlimited ? 0.0 : (1.0 / std::max(1, target_fps));
  auto last_write = std::chrono::steady_clock::now() - std::chrono::seconds(1);
  int n = 0, written = 0;
  auto t_start = std::chrono::steady_clock::now();

  while (max_frames < 0 || written < max_frames) {
    if (!listener.waitForNewFrame(frames, 10 * 1000)) {
      std::cerr << "timeout waiting for frame\n";
      break;
    }
    auto now = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(now - last_write).count();
    if (unlimited || dt >= min_dt) {
      bool ok = false;
      double ts = std::chrono::duration<double>(
                      std::chrono::system_clock::now().time_since_epoch()
                  )
                      .count();

      if (want_color) {
        libfreenect2::Frame* rgb = frames[libfreenect2::Frame::Color];
        if (rgb && rgb->data) {
          const int w = static_cast<int>(rgb->width);
          const int h = static_cast<int>(rgb->height);
          if (use_shm && shm.ok) {
            // libfreenect2 color is BGRX on Linux (byte0=B) — publish as-is for OpenCV.
            shm.publish(rgb->data, static_cast<uint32_t>(w), static_cast<uint32_t>(h),
                        BWK_FMT_RGBX, ts);
            ok = true;
          }
          // Optional rare debug JPEG (off hot path). Use BGR for TurboJPEG.
          if (write_jpeg && tj && (written % 15 == 0)) {
            // TJPF_BGR matches freenect2 byte order
            unsigned char* jpegBuf = nullptr;
            unsigned long jpegSize = 0;
            if (tjCompress2(tj, rgb->data, w, 0, h, TJPF_BGR, &jpegBuf, &jpegSize,
                            TJSAMP_420, quality, TJFLAG_FASTDCT) == 0 && jpegBuf) {
              write_jpeg_file(tmp_color.c_str(), jpegBuf, jpegSize);
              tjFree(jpegBuf);
              std::rename(tmp_color.c_str(), final_color.c_str());
            }
          }
        }
      }

      if (want_depth && depth_shm.ok) {
        libfreenect2::Frame* depth = nullptr;
        auto dit = frames.find(libfreenect2::Frame::Depth);
        if (dit != frames.end()) depth = dit->second;
        if (depth && depth->data && depth->width >= 16 && depth->height >= 16) {
          const bool do_align = want_color && registration != nullptr && (written % 2 == 0);
          depth_shm.publish(
              reinterpret_cast<const float*>(depth->data),
              static_cast<int>(depth->width),
              static_cast<int>(depth->height),
              ts,
              registration,
              do_align);
        }
      }

      if (want_ir) {
        libfreenect2::Frame* ir = frames[libfreenect2::Frame::Ir];
        if (ir && ir->data) {
          const int w = static_cast<int>(ir->width);
          const int h = static_cast<int>(ir->height);
          if (w * h * 4 <= static_cast<int>(ir_rgbx.size())) {
            ir_float_to_rgbx(reinterpret_cast<const float*>(ir->data), w, h, ir_rgbx.data());
            if (use_shm && shm.ok && !want_color) {
              shm.publish(ir_rgbx.data(), static_cast<uint32_t>(w), static_cast<uint32_t>(h),
                          BWK_FMT_IR_GRAY, ts);
              ok = true;
            }
          }
        }
      }

      if (ok) {
        last_write = now;
        ++written;
      }
    }
    listener.release(frames);
    ++n;
  }

  auto t_end = std::chrono::steady_clock::now();
  double elapsed = std::chrono::duration<double>(t_end - t_start).count();
  double ach = written / std::max(elapsed, 0.001);

  dev->stop();
  dev->close();
  delete registration;
  depth_shm.close();
  shm.close();
  if (tj) tjDestroy(tj);

  std::cerr << "grabber exit frames_seen=" << n
            << " written=" << written
            << " elapsed=" << elapsed
            << " ach_fps=" << ach
            << "\n";
  return 0;
}
