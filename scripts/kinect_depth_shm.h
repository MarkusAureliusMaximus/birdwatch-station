// Compact depth shm: native 512x424 + optional color-aligned 480x270 (uint16 mm).
// POSIX name: /birdwatch_kinect_depth
//
// 0 mm = invalid / sunlight / out of range.

#pragma once
#include <stdint.h>

#define BWK_DEPTH_SHM_NAME "/birdwatch_kinect_depth"
#define BWK_DEPTH_MAGIC 0x44574B42u /* 'BKWD' */
#define BWK_DEPTH_VERSION 1u
#define BWK_DEPTH_HEADER 64u
#define BWK_DEPTH_NW 512u
#define BWK_DEPTH_NH 424u
#define BWK_DEPTH_AW 480u
#define BWK_DEPTH_AH 270u
#define BWK_DEPTH_NATIVE_BYTES (BWK_DEPTH_NW * BWK_DEPTH_NH * 2u)
#define BWK_DEPTH_ALIGN_BYTES (BWK_DEPTH_AW * BWK_DEPTH_AH * 2u)
#define BWK_DEPTH_SHM_BYTES \
  (BWK_DEPTH_HEADER + BWK_DEPTH_NATIVE_BYTES + BWK_DEPTH_ALIGN_BYTES)

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BwkDepthHeader {
  uint32_t magic;
  uint32_t version;
  uint32_t native_w;
  uint32_t native_h;
  uint32_t aligned_w;
  uint32_t aligned_h;
  uint32_t frame_seq;
  uint32_t flags; /* bit0 = aligned valid (color registration ran) */
  double timestamp;
  uint32_t writer_pid;
  uint32_t reserved0;
  uint8_t reserved[16];
} BwkDepthHeader;

#ifdef __cplusplus
}
#endif

typedef char bwk_depth_header_size_check[(sizeof(BwkDepthHeader) <= BWK_DEPTH_HEADER) ? 1 : -1];
