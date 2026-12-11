// Shared-memory frame protocol between kinect_grabber and Python.
// Layout in /dev/shm/birdwatch_kinect_v2 (POSIX shm name: /birdwatch_kinect_v2)
//
// [ Header 256 bytes ]
// [ Slot 0: width * height * 4 RGBX ]
// [ Slot 1: width * height * 4 RGBX ]
//
// Writer flips active_slot and bumps frame_seq after a full copy.
// Reader samples frame_seq; if it changes, uses active_slot (with seq re-check).

#pragma once
#include <stdint.h>

#define BWK_SHM_NAME "/birdwatch_kinect_v2"
#define BWK_MAGIC 0x32574B42u /* 'BKW2' little-endian-ish */
#define BWK_VERSION 1u
#define BWK_HEADER_SIZE 256u
#define BWK_MAX_W 1920u
#define BWK_MAX_H 1080u
#define BWK_BPP 4u /* RGBX */
#define BWK_SLOT_BYTES (BWK_MAX_W * BWK_MAX_H * BWK_BPP)
#define BWK_SHM_BYTES (BWK_HEADER_SIZE + 2u * BWK_SLOT_BYTES)

#define BWK_FMT_RGBX 1u
#define BWK_FMT_IR_GRAY 2u /* packed as RGBX gray replicated or single plane - we use RGBX gray */

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BwkHeader {
  uint32_t magic;
  uint32_t version;
  uint32_t width;
  uint32_t height;
  uint32_t stride;     /* bytes per row */
  uint32_t format;     /* BWK_FMT_* */
  uint32_t active_slot; /* 0 or 1 — last completed write */
  uint32_t frame_seq;  /* increments every published frame */
  double timestamp;    /* wall time seconds */
  uint32_t writer_pid;
  uint32_t flags;
  uint8_t reserved[BWK_HEADER_SIZE - 48];
} BwkHeader;

#ifdef __cplusplus
}
#endif

// Compile-time check
typedef char bwk_header_size_check[(sizeof(BwkHeader) <= BWK_HEADER_SIZE) ? 1 : -1];
