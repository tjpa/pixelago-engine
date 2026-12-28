// Decoded video frames to 8-bit RGB: any chroma layout the decoder gives, 8 to 16 bits, turned upright. One thread a
// pixel.

typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64;

// How a frame lies on the GPU and what its values mean (the engine's `Look`, field for field).
struct Look {
  u32 pitch;           // bytes a row
  u32 rows;            // rows of luma, before the chroma
  int left, top;       // the part that is shown
  int w, h;
  int sub_x, sub_y;    // luma samples a chroma sample, each way
  int apart;           // chroma in two planes, not in pairs
  int wide;            // 16 bits a value, the picture's in the top ones
  int turn;            // quarter turns clockwise
  int curve;           // 0: as it is, 1: PQ, 2: HLG, both to SDR
  int gbr;             // the planes are green, blue and red
  int wide_primaries;  // BT.2020 primaries
  float y0, ys, cs;    // black, and the scales of luma and chroma, in 8-bit units
  float rv, gu, gv, bu;
};

static __device__ float at(const u8* p, const Look& k, u64 row, int x) {
  const u8* r = p + row * k.pitch;
  return k.wide ? ((const unsigned short*)r)[x] / 256.0f : (float)r[x];
}

static __device__ int within(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

// chroma `c` (0, 1) at luma place (x, y): straight between its samples, which are level with the left column of each
// pair and between its rows
static __device__ float chroma(const u8* p, const Look& k, int c, int x, int y) {
  float fx = (float)x / k.sub_x, fy = k.sub_y == 2 ? (y - 0.5f) / 2.0f : (float)y;
  int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
  float ax = fx - x0, ay = fy - y0;
  int lx = k.left / k.sub_x, hx = (k.left + k.w - 1) / k.sub_x;
  int ly = k.top / k.sub_y, hy = (k.top + k.h - 1) / k.sub_y;
  float v = 0.0f;
  for (int i = 0; i < 4; i++) {
    float f = (i & 1 ? ax : 1.0f - ax) * (i & 2 ? ay : 1.0f - ay);
    if (f == 0.0f) continue;
    int sx = within(x0 + (i & 1), lx, hx), sy = within(y0 + (i >> 1), ly, hy);
    v += f * (k.apart ? at(p, k, (u64)k.rows * (1 + c) + sy, sx) : at(p, k, (u64)k.rows + sy, 2 * sx + c));
  }
  return v;
}

// light, 1 at the white of an SDR screen (203 candelas)
static __device__ float pq(float v) {
  float p = powf(fmaxf(v, 0.0f), 1.0f / 78.84375f);
  return powf(fmaxf(p - 0.8359375f, 0.0f) / (18.8515625f - 18.6875f * p), 1.0f / 0.1593017578125f) * (10000.0f / 203.0f);
}
static __device__ float hlg(float v) {
  v = fmaxf(v, 0.0f);
  return v <= 0.5f ? v * v / 3.0f : (expf((v - 0.55991073f) / 0.17883277f) + 0.28466892f) / 12.0f;
}

extern "C" __global__ void v_rgb(const u8* src, u8* o, Look k, u32 n) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int ow = k.turn & 1 ? k.h : k.w;
  int ox = i % ow, oy = i / ow, x, y;
  switch (k.turn) {
    case 1: x = oy; y = k.h - 1 - ox; break;
    case 2: x = k.w - 1 - ox; y = k.h - 1 - oy; break;
    case 3: x = k.w - 1 - oy; y = ox; break;
    default: x = ox; y = oy;
  }
  x += k.left;
  y += k.top;
  float l = (at(src, k, y, x) - k.y0) * k.ys, u = chroma(src, k, 0, x, y), v = chroma(src, k, 1, x, y);
  float c[3];
  if (k.gbr) {
    c[0] = (v - k.y0) * k.ys, c[1] = l, c[2] = (u - k.y0) * k.ys;
  } else {
    u = (u - 128.0f) * k.cs, v = (v - 128.0f) * k.cs;
    c[0] = l + k.rv * v, c[1] = l - k.gu * u - k.gv * v, c[2] = l + k.bu * u;
  }
  if (k.curve) {
    if (k.curve == 1) {
      for (int j = 0; j < 3; j++) c[j] = pq(c[j]);
    } else {
      // (as a screen of 1000 candelas shows it)
      for (int j = 0; j < 3; j++) c[j] = hlg(c[j]);
      float s = powf(fmaxf(0.2627f * c[0] + 0.678f * c[1] + 0.0593f * c[2], 1e-6f), 0.2f) * (1000.0f / 203.0f);
      for (int j = 0; j < 3; j++) c[j] *= s;
    }
  }
  if (k.curve && k.wide_primaries) {
    float r = c[0], g = c[1], b = c[2];
    c[0] = 1.660491f * r - 0.587641f * g - 0.072850f * b;
    c[1] = -0.124550f * r + 1.132900f * g - 0.008349f * b;
    c[2] = -0.018151f * r - 0.100579f * g + 1.118730f * b;
  }
  if (k.curve) {
    // what is brighter than an SDR screen's white is brought under it, its hue kept
    float m = fmaxf(c[0], fmaxf(c[1], c[2])), knee = 0.6f;
    float s = m > knee ? (knee + (1.0f - knee) * (1.0f - expf((knee - m) / (1.0f - knee)))) / m : 1.0f;
    for (int j = 0; j < 3; j++) c[j] = powf(fmaxf(c[j] * s, 0.0f), 1.0f / 2.2f);
  }
  for (int j = 0; j < 3; j++) o[(u64)i * 3 + j] = (u8)(fminf(fmaxf(c[j], 0.0f), 1.0f) * 255.0f + 0.5f);
}
