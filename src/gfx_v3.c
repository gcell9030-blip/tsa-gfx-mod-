#define _GNU_SOURCE
/*
 * src/gfx_v3.c - Same-Frame Deferred Shadow Composite for Trainz Simulator 3
 * Target: Android ARMv7 / GLES 2.0 (Mali-G57 friendly)
 *
 * Arsitektur & Batasan Utama:
 *   - NOL suntik shader material Trainz (glShaderSource strictly read-only passthrough).
 *   - NOL g_prev / odp / cam_dp (tidak ada matrix frame sebelumnya / delta pose).
 *   - Baca mainLightDir (fallback: sunDir / lightDir) agar bayangan berputar penuh
 *     mengikuti jam di dalam game.
 *   - Pipeline 3-pass same-frame (dipicu sebelum draw HUD/UI pertama; fallback eglSwapBuffers):
 *       Pass 0: Konsensus frustum perspektif (fx, fy, cx, cy, p22, p23) & konsensus arah matahari.
 *       Pass 1: Scene depth prepass dari draw list frame ini (VM_i = P^-1 * raw_mvp).
 *       Pass 2: Directional light ortho shadow map(s) di camera-view space (near + far cascade).
 *       Pass 3: Full-screen multiplicative deferred shadow composite (edge-preserving depth normals,
 *               normal-offset + slope bias, PCF 1/5/9 tap, cascade blend, cool-sky tint, dist fade).
 *   - Siap dikompilasi workflow GitHub Actions NDK 27 yang sama:
 *       armv7a-linux-androideabi21-clang -shared -fPIC -O2 -Wall -Wextra -Wno-unused-parameter \
 *         src/gfx_v3.c -o build/libtrainz_gfx.so -llog -lGLESv2 -lEGL -ldl
 *     (tanpa ketergantungan -lm).
 *   - Auto-probe GL_OES_depth_texture (UINT -> USHORT) + fallback otomatis 24-bit RGB packed depth.
 */

#include <EGL/egl.h>
#include <GLES2/gl2.h>
#include <android/log.h>
#include <ctype.h>
#include <dlfcn.h>
#include <elf.h>
#include <errno.h>
#include <jni.h>
#include <link.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifndef R_ARM_GLOB_DAT
#define R_ARM_GLOB_DAT 21
#endif
#ifndef R_ARM_JUMP_SLOT
#define R_ARM_JUMP_SLOT 22
#endif

#ifndef GL_TEXTURE_MAX_ANISOTROPY_EXT
#define GL_TEXTURE_MAX_ANISOTROPY_EXT 0x84FE
#endif
#ifndef GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT
#define GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT 0x84FF
#endif

#define TAG        "TrainzGfx"
#define BASE_DIR   "/sdcard/Trainz"
#define CFG_PATH   "/sdcard/Trainz/gfx.cfg"
#define LOG_PATH   "/sdcard/Trainz/gfx.log"
#define DUMP_DIR   "/sdcard/Trainz/shaders_dump"

#define MAX_SH_BYTES  (512u * 1024u)
#define SH_CAP        256
#define PROG_CAP      256
#define MAX_ATTR      16
#define REC_CAP       4096
#define SUN_VOTE_CAP  128
#define AF_BIT_WORDS  2048
#define MAX_SAVED_TEX 8
#define MAX_SAVED_AT  8

#define DFMT_NONE     0
#define DFMT_DEPTH32  1
#define DFMT_DEPTH16  2
#define DFMT_RGB24    3

enum ProgRole {
    ROLE_UNKNOWN    = 0,
    ROLE_IGNORE     = 1,
    ROLE_SKY        = 2,
    ROLE_WORLD      = 3,
    ROLE_ALPHA      = 4,
    ROLE_WORLD_SKIN = 5
};

/* ---------- Hook typedefs & original function pointers ---------- */

typedef void (*pfn_ShaderSource)(GLuint, GLsizei, const GLchar *const *, const GLint *);
typedef void (*pfn_CompileShader)(GLuint);
typedef void (*pfn_AttachShader)(GLuint, GLuint);
typedef void (*pfn_LinkProgram)(GLuint);
typedef void (*pfn_UseProgram)(GLuint);
typedef void (*pfn_DeleteShader)(GLuint);
typedef void (*pfn_DeleteProgram)(GLuint);
typedef void (*pfn_UniformMatrix4fv)(GLint, GLsizei, GLboolean, const GLfloat *);
typedef void (*pfn_Uniform3fv)(GLint, GLsizei, const GLfloat *);
typedef void (*pfn_Uniform3f)(GLint, GLfloat, GLfloat, GLfloat);
typedef void (*pfn_Uniform4fv)(GLint, GLsizei, const GLfloat *);
typedef void (*pfn_Uniform4f)(GLint, GLfloat, GLfloat, GLfloat, GLfloat);
typedef void (*pfn_Uniform1i)(GLint, GLint);
typedef void (*pfn_Uniform1f)(GLint, GLfloat);
typedef void (*pfn_VertexAttribPointer)(GLuint, GLint, GLenum, GLboolean, GLsizei, const void *);
typedef void (*pfn_EnableVertexAttribArray)(GLuint);
typedef void (*pfn_DisableVertexAttribArray)(GLuint);
typedef void (*pfn_BindBuffer)(GLenum, GLuint);
typedef void (*pfn_BufferData)(GLenum, GLsizeiptr, const void *, GLenum);
typedef void (*pfn_BufferSubData)(GLenum, GLintptr, GLsizeiptr, const void *);
typedef void (*pfn_DeleteBuffers)(GLsizei, const GLuint *);
typedef void (*pfn_ActiveTexture)(GLenum);
typedef void (*pfn_BindTexture)(GLenum, GLuint);
typedef void (*pfn_TexParameteri)(GLenum, GLenum, GLint);
typedef void (*pfn_Viewport)(GLint, GLint, GLsizei, GLsizei);
typedef void (*pfn_Enable)(GLenum);
typedef void (*pfn_Disable)(GLenum);
typedef void (*pfn_DepthMask)(GLboolean);
typedef void (*pfn_CullFace)(GLenum);
typedef void (*pfn_FrontFace)(GLenum);
typedef void (*pfn_Clear)(GLbitfield);
typedef void (*pfn_BindFramebuffer)(GLenum, GLuint);
typedef void (*pfn_Scissor)(GLint, GLint, GLsizei, GLsizei);
typedef void (*pfn_DrawElements)(GLenum, GLsizei, GLenum, const void *);
typedef void (*pfn_DrawArrays)(GLenum, GLint, GLsizei);
typedef EGLBoolean (*pfn_eglChooseConfig)(EGLDisplay, const EGLint *, EGLConfig *, EGLint, EGLint *);
typedef EGLBoolean (*pfn_eglSwapBuffers)(EGLDisplay, EGLSurface);

static pfn_ShaderSource             g_orig_ShaderSource = NULL;
static pfn_CompileShader            g_orig_CompileShader = NULL;
static pfn_AttachShader             g_orig_AttachShader = NULL;
static pfn_LinkProgram              g_orig_LinkProgram = NULL;
static pfn_UseProgram               g_orig_UseProgram = NULL;
static pfn_DeleteShader             g_orig_DeleteShader = NULL;
static pfn_DeleteProgram            g_orig_DeleteProgram = NULL;
static pfn_UniformMatrix4fv         g_orig_UniformMatrix4fv = NULL;
static pfn_Uniform3fv               g_orig_Uniform3fv = NULL;
static pfn_Uniform3f                g_orig_Uniform3f = NULL;
static pfn_Uniform4fv               g_orig_Uniform4fv = NULL;
static pfn_Uniform4f                g_orig_Uniform4f = NULL;
static pfn_Uniform1i                g_orig_Uniform1i = NULL;
static pfn_Uniform1f                g_orig_Uniform1f = NULL;
static pfn_VertexAttribPointer      g_orig_VertexAttribPointer = NULL;
static pfn_EnableVertexAttribArray  g_orig_EnableVertexAttribArray = NULL;
static pfn_DisableVertexAttribArray g_orig_DisableVertexAttribArray = NULL;
static pfn_BindBuffer               g_orig_BindBuffer = NULL;
static pfn_BufferData               g_orig_BufferData = NULL;
static pfn_BufferSubData            g_orig_BufferSubData = NULL;
static pfn_DeleteBuffers            g_orig_DeleteBuffers = NULL;
static pfn_ActiveTexture            g_orig_ActiveTexture = NULL;
static pfn_BindTexture              g_orig_BindTexture = NULL;
static pfn_TexParameteri            g_orig_TexParameteri = NULL;
static pfn_Viewport                 g_orig_Viewport = NULL;
static pfn_Enable                   g_orig_Enable = NULL;
static pfn_Disable                  g_orig_Disable = NULL;
static pfn_DepthMask                g_orig_DepthMask = NULL;
static pfn_CullFace                 g_orig_CullFace = NULL;
static pfn_FrontFace                g_orig_FrontFace = NULL;
static pfn_Clear                    g_orig_Clear = NULL;
static pfn_BindFramebuffer          g_orig_BindFramebuffer = NULL;
static pfn_Scissor                  g_orig_Scissor = NULL;
static pfn_DrawElements             g_orig_DrawElements = NULL;
static pfn_DrawArrays               g_orig_DrawArrays = NULL;
static pfn_eglChooseConfig          g_orig_eglChooseConfig = NULL;
static pfn_eglSwapBuffers           g_orig_eglSwapBuffers = NULL;

#define C_ORIG(fn, ...) ((g_orig_##fn ? g_orig_##fn : gl##fn)(__VA_ARGS__))

/* ---------- Direct system GL pointers (bypass hooks / libtrainz_modern) ---------- */

static pfn_Viewport         g_sys_Viewport = NULL;
static pfn_ShaderSource     g_sys_ShaderSource = NULL;
static pfn_CompileShader    g_sys_CompileShader = NULL;
static pfn_UniformMatrix4fv g_sys_UniformMatrix4fv = NULL;
static int g_sys_inited = 0;

static void init_sys_gl(void) {
    if (g_sys_inited) return;
    g_sys_inited = 1;
    void *h = dlopen("libGLESv2.so", RTLD_LAZY);
    if (h) {
        g_sys_Viewport         = (pfn_Viewport)dlsym(h, "glViewport");
        g_sys_ShaderSource     = (pfn_ShaderSource)dlsym(h, "glShaderSource");
        g_sys_CompileShader    = (pfn_CompileShader)dlsym(h, "glCompileShader");
        g_sys_UniformMatrix4fv = (pfn_UniformMatrix4fv)dlsym(h, "glUniformMatrix4fv");
    }
}

/* ---------- Portable math helpers (no -lm needed) ---------- */

static inline float gf_abs(float x) { return x < 0.0f ? -x : x; }
static inline float gf_clamp(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
static inline float gf_min(float a, float b) { return a < b ? a : b; }
static inline float gf_max(float a, float b) { return a > b ? a : b; }

static float gf_sqrt(float x) {
    if (x <= 0.0f) return 0.0f;
    union { float f; uint32_t i; } u;
    u.f = x;
    u.i = 0x1fbd1df5u + (u.i >> 1);
    float y = u.f;
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    return y;
}

static inline float gf_dot3(const float a[3], const float b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static inline void gf_cross3(const float a[3], const float b[3], float out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

static int gf_norm3(float v[3]) {
    float l2 = gf_dot3(v, v);
    if (l2 < 1e-10f) return 0;
    float inv = 1.0f / gf_sqrt(l2);
    v[0] *= inv; v[1] *= inv; v[2] *= inv;
    return 1;
}

static void mat4_identity(float m[16]) {
    memset(m, 0, 16 * sizeof(float));
    m[0] = 1.0f; m[5] = 1.0f; m[10] = 1.0f; m[15] = 1.0f;
}

static void mat4_transpose(const float src[16], float dst[16]) {
    for (int c = 0; c < 4; c++) {
        for (int r = 0; r < 4; r++) {
            dst[c * 4 + r] = src[r * 4 + c];
        }
    }
}

static void mat4_mul(const float a[16], const float b[16], float out[16]) {
    float tmp[16];
    for (int c = 0; c < 4; c++) {
        for (int r = 0; r < 4; r++) {
            tmp[c * 4 + r] =
                a[0 * 4 + r] * b[c * 4 + 0] +
                a[1 * 4 + r] * b[c * 4 + 1] +
                a[2 * 4 + r] * b[c * 4 + 2] +
                a[3 * 4 + r] * b[c * 4 + 3];
        }
    }
    memcpy(out, tmp, sizeof(tmp));
}

static void mat4_ortho(float l, float r, float b, float t, float n, float f, float out[16]) {
    memset(out, 0, 16 * sizeof(float));
    out[0]  = 2.0f / (r - l);
    out[5]  = 2.0f / (t - b);
    out[10] = -2.0f / (f - n);
    out[12] = -(r + l) / (r - l);
    out[13] = -(t + b) / (t - b);
    out[14] = -(f + n) / (f - n);
    out[15] = 1.0f;
}

static void mat4_lookat(const float eye[3], const float center[3], const float up[3], float out[16]) {
    float f[3] = { center[0] - eye[0], center[1] - eye[1], center[2] - eye[2] };
    if (!gf_norm3(f)) { f[0] = 0.0f; f[1] = 0.0f; f[2] = -1.0f; }
    float r[3];
    gf_cross3(f, up, r);
    if (!gf_norm3(r)) {
        float alt[3] = { 1.0f, 0.0f, 0.0f };
        gf_cross3(f, alt, r);
        gf_norm3(r);
    }
    float u[3];
    gf_cross3(r, f, u);

    out[0]  = r[0];  out[4]  = r[1];  out[8]  = r[2];  out[12] = -gf_dot3(r, eye);
    out[1]  = u[0];  out[5]  = u[1];  out[9]  = u[2];  out[13] = -gf_dot3(u, eye);
    out[2]  = -f[0]; out[6]  = -f[1]; out[10] = -f[2]; out[14] =  gf_dot3(f, eye);
    out[3]  = 0.0f;  out[7]  = 0.0f;  out[11] = 0.0f;  out[15] = 1.0f;
}

/* ---------- Config ---------- */

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static int   g_installed = 0;

static int   g_cfg_enabled = 1;
static int   g_cfg_dump = 0;
static int   g_cfg_log = 1;

static int   g_shadow_mode = 1;          /* 0=off, 1=deferred composite, 2=debug overlay */
static int   g_scene_depth_scale = 1;    /* 1=full-res scene depth, 2=half-res (faster) */
static int   g_sh_size = 1536;
static float g_sh_range = 28.0f;
static float g_sh_depth = 160.0f;
static float g_sh_focus = 14.0f;
static int   g_sh_far_on = 1;
static int   g_sh_far_size = 1024;
static float g_sh_far_range = 160.0f;
static float g_sh_far_depth = 320.0f;
static float g_sh_far_focus = 110.0f;
static float g_sh_str = 0.72f;
static float g_sh_tint = 0.10f;
static float g_sh_lift = 0.08f;
static float g_sh_bias = 0.0018f;
static float g_sh_bias_scale = 3.0f;
static float g_sh_normal_off = 0.14f;
static float g_sh_poly_f = 2.8f;
static float g_sh_poly_u = 2.0f;
static int   g_sh_pcf = 5;               /* 1, 5, or 9 */
static int   g_sh_cull = 0;              /* 0=off, 1=GL_BACK, 2=GL_FRONT */
static int   g_sh_skip_blend = 0;
static int   g_sh_cast_skin = 1;
static int   g_sh_cast_alpha = 1;
static int   g_sh_skip_alpha_nocut = 0;
static float g_sh_alpha_cut = 0.45f;
static float g_sh_fade_dist = 200.0f;
static int   g_sh_force_rgba = 1;

static int   g_sh_sun_auto = 1;
static int   g_ssao_on = 0;
static float g_ssao_str = 0.65f;
static float g_ssao_rad = 0.60f;
static int   g_bloom_on = 1;
static float g_bloom_str = 0.36f;
static float g_bloom_thresh = 0.78f;
static float g_bloom_knee = 0.25f;
static float g_bloom_tight = 0.40f;
/* --- Compile-time tuning (tanpa gfx.cfg, langsung tanam di .so) --- */
#define GFX_USE_CFG_FILE 0       /* 0 = abaikan /sdcard/Trainz/gfx.cfg */
#define GR_HYB_ENABLED      1       /* 1 = Hybrid (2D 64-tap tajam + 3D shadow-map) */
#define GR_HYB_2D_STRENGTH  0.85f   /* intensitas sinar tajam sela daun/gantry */
#define GR_HYB_2D_Q         0.973f  /* jangkauan sinar 2D (0.973 -> ~82% menuju matahari) */
#define GR_HYB_2D_DECAY     0.965f  /* peluruhan sinar per tap efektif */
#define GR_HYB_3D_STRENGTH  0.55f   /* intensitas 3D saat matahari di samping/luar layar */
#define GR_HYB_3D_MAX_DIST  65.0f   /* jarak raymarch 3D lebih rapat (~5.4m/step) */
#define GR_HYB_3D_SCATTER_G 0.72f   /* Henyey-Greenstein g (0..0.9) */
#define GR_HYB_3D_BIAS      0.0012f /* bias depth shadow map untuk raymarch 3D */
#define REFL_ENABLED      1      /* 1 = refleksi (sky-env + SSR + specular) */
#define REFL_MASK_ENABLED 1      /* 1 = pakai g_rt_refl_mask (bukan heuristik warna) */
#define REFL_MASK_SCALE   2      /* 2 = half-res (ringan di Mali-G57), 1 = full-res */
#define REFL_SSR_ENABLED  1      /* 1 = SSR 10-step + 2 binary refinement */
#define REFL_STRENGTH     0.42f
#define REFL_SPEC         0.48f
#define REFL_GLOSS        0.72f
#define REFL_DIST         220.0f
#define DUMP_REFL_SHADERS 0      /* ubah 1 sekali buat catat nama .vsh/.fsh air/kaca, lalu balikin 0 */

#define REFL_LOG_PATH "/sdcard/Trainz/refl_shaders.log"

#define REFL_KIND_NONE       0
#define REFL_KIND_RUST_GLOSS 1
#define REFL_KIND_GLOSS      2
#define REFL_KIND_GLASS      3
#define REFL_KIND_WATER      4

/* Isi nama shader hasil DUMP_REFL_SHADERS=1 kalau ada yang belum terdeteksi otomatis */
static const char *const REFL_EXTRA_WATER_FS[] = { NULL }; /* mis. "fsWater.fsh", NULL */
static const char *const REFL_EXTRA_GLASS_FS[] = { NULL }; /* mis. "fsGlass.fsh", NULL */
static const char *const REFL_EXTRA_GLOSS_FS[] = { NULL }; /* mis. "fsChrome.fsh", NULL */

static int   g_godrays_on  = GR_HYB_ENABLED;
static float g_godrays_str = GR_HYB_2D_STRENGTH;
static float g_gr_2d_q     = GR_HYB_2D_Q;
static float g_gr_2d_decay = GR_HYB_2D_DECAY;
static float g_gr_3d_str   = GR_HYB_3D_STRENGTH;
static float g_gr_max_dist = GR_HYB_3D_MAX_DIST;
static float g_gr_scatter  = GR_HYB_3D_SCATTER_G;
static float g_gr_bias     = GR_HYB_3D_BIAS;
static int   g_sun_on = 1;
static float g_sun_str = 0.85f;
static int   g_refl_on = REFL_ENABLED;
static float g_refl_str = REFL_STRENGTH;
static float g_refl_spec = REFL_SPEC;
static float g_refl_gloss = REFL_GLOSS;
static float g_refl_dist = REFL_DIST;
static int   g_refl_ssr = REFL_SSR_ENABLED;
static int   g_post_tonemap = 1;
static float g_post_exposure = 1.03f;
static int   g_sh_sun_flip = 1;
static int   g_sh_auto_flip_neg = 0;
static float g_sun_cfg[3] = { 0.45f, 0.78f, 0.42f };

static int   g_fog_on = 1;
static float g_fog_end = 320.0f;
static float g_fog_start = 90.0f;
static float g_fog_density = 0.65f;
static float g_fog_curve = 1.5f;
static float g_fog_r = 0.72f;
static float g_fog_g = 0.78f;
static float g_fog_b = 0.86f;
static float g_far_clip = 650.0f;
#define UI_CFG_PATH "/sdcard/Trainz/gfx_ui.cfg"
static int   g_res_scale = 100;
static int   g_base_saved = 0, g_base_sh_mode = 1, g_base_fog_on = 1;
static float g_base_fog_start = 90.0f, g_base_fog_end = 320.0f;
static int   g_ui_override = 0, g_ui_dirty = 0;
static int   g_pend_mask = 0, g_pend_res = 100, g_pend_sh = 512;
static uint32_t g_pend_far = 0;
static inline uint32_t f2u32(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float u322f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static int   g_mir_res = 100, g_mir_sh = 1536;
static uint32_t g_mir_far = 0x44228000u; /* 650.0f */

struct RT3D { GLuint fbo, tex, rbo; int w, h; };
static struct RT3D g_rt_3d = {0, 0, 0, 0, 0};
static GLuint g_prog_blit3d = 0;
static GLint  g_loc_b3d_tex = -1;
static int    g_rt_3d_active = 0;
static int    g_rt_3d_full_w = 0, g_rt_3d_full_h = 0;
static GLuint g_game_cur_fbo = 0;
static int    g_3d_draws_est = 0, g_last_3d_draws = 0, g_last_world_draws = 0, g_empty_begins = 0;
static int    g_fb_log_cnt = 0;
static GLuint g_fb_log_seen[16];
static int   g_aniso = 8;
static int   g_highp_uv = 1;
static int   g_vsync = -1;
static int   g_vsync_applied = -99;
static EGLDisplay g_vsync_dpy = EGL_NO_DISPLAY;
static EGLSurface g_vsync_surf = EGL_NO_SURFACE;

#if GFX_USE_CFG_FILE
static time_t   g_cfg_mtime = 0;
#endif
static uint32_t g_cfg_chk_frame = 0;

/* ---------- Logging ---------- */

static pthread_mutex_t g_log_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_log_inited = 0;
static uint32_t g_log_lines = 0;

static void ensure_dir(const char *path) {
    mkdir(path, 0775);
}

#if DUMP_REFL_SHADERS
static pthread_mutex_t g_refl_log_mu = PTHREAD_MUTEX_INITIALIZER;
static uint32_t g_refl_log_lines = 0;

static void refl_dump_log(const char *msg) {
    if (!msg) return;
    __android_log_print(ANDROID_LOG_INFO, TAG, "%s", msg);
    pthread_mutex_lock(&g_refl_log_mu);
    if (g_refl_log_lines < 300) {
        ensure_dir(BASE_DIR);
        FILE *fp = fopen(REFL_LOG_PATH, g_refl_log_lines == 0 ? "w" : "a");
        if (fp) {
            fprintf(fp, "%s\n", msg);
            fclose(fp);
            g_refl_log_lines++;
        }
    }
    pthread_mutex_unlock(&g_refl_log_mu);
}
#endif

static void glog(const char *msg) {
    if (!g_cfg_log || !msg) return;
    __android_log_print(ANDROID_LOG_INFO, TAG, "%s", msg);
    pthread_mutex_lock(&g_log_mu);
    if (g_log_lines < 600) {
        if (!g_log_inited) {
            ensure_dir(BASE_DIR);
            g_log_inited = 1;
        }
        FILE *fp = fopen(LOG_PATH, g_log_lines == 0 ? "w" : "a");
        if (fp) {
            fprintf(fp, "%s\n", msg);
            fclose(fp);
            g_log_lines++;
        }
    }
    pthread_mutex_unlock(&g_log_mu);
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

#if GFX_USE_CFG_FILE
static char *trim_ws(char *s) {
    while (*s && isspace((unsigned char)*s)) s++;
    size_t n = strlen(s);
    while (n > 0 && isspace((unsigned char)s[n - 1])) s[--n] = '\0';
    return s;
}
#endif

static int   g_ui_ov_mask = 0; /* 1=res_scale, 2=shadow_size, 4=far_clip */
static int   g_sh_base_saved = 0, g_sh_base_mode = 1, g_sh_base_size = 1024, g_sh_base_far = 512;
static int   g_fc_base_saved = 0, g_fc_base_fog_on = 0;
static float g_fc_base_val = 0.0f, g_fc_base_fog_start = 90.0f, g_fc_base_fog_end = 320.0f;

static void ui_save_sh_base(void) {
    if (g_sh_base_saved) return;
    g_sh_base_mode = g_shadow_mode > 0 ? g_shadow_mode : (g_base_sh_mode > 0 ? g_base_sh_mode : 1);
    g_sh_base_size = g_sh_size;
    g_sh_base_far  = g_sh_far_size;
    g_sh_base_saved = 1;
}

static void ui_save_fc_base(void) {
    if (g_fc_base_saved) return;
    g_fc_base_val       = g_far_clip;
    g_fc_base_fog_on    = g_fog_on;
    g_fc_base_fog_start = g_fog_start;
    g_fc_base_fog_end   = g_fog_end;
    g_fc_base_saved = 1;
}

static void save_ui_cfg(void) {
    if (g_ui_ov_mask == 0) {
        remove(UI_CFG_PATH);
        return;
    }
    FILE *f = fopen(UI_CFG_PATH, "w");
    if (!f) return;
    if (g_ui_ov_mask & 1)
        fprintf(f, "res_scale=%d\n", g_res_scale);
    if (g_ui_ov_mask & 2)
        fprintf(f, "shadow_size=%d\n", (g_shadow_mode > 0) ? g_sh_size : 0);
    if (g_ui_ov_mask & 4)
        fprintf(f, "far_clip=%.0f\n", g_far_clip);
    fclose(f);
}

static void load_ui_cfg(void) {
    FILE *f = fopen(UI_CFG_PATH, "r");
    if (!f) return;
    char ln[128];
    while (fgets(ln, sizeof(ln), f)) {
        char *eq = strchr(ln, '=');
        if (!eq) continue;
        *eq = '\0';
        char *k = ln, *v = eq + 1;
        while (*k == ' ' || *k == '\t') k++;
        if (strcmp(k, "res_scale") == 0) {
            int r = atoi(v);
            g_res_scale = r < 40 ? 40 : (r > 100 ? 100 : r);
            g_ui_ov_mask |= 1;
        } else if (strcmp(k, "shadow_size") == 0) {
            ui_save_sh_base();
            int sz = atoi(v);
            if (sz <= 0) g_shadow_mode = 0;
            else {
                g_shadow_mode = g_sh_base_mode > 0 ? g_sh_base_mode : 1;
                g_sh_size = sz > 2048 ? 2048 : (sz < 256 ? 256 : sz);
                g_sh_far_size = (g_sh_size >= 1024 && g_sh_base_far > 512)
                                ? g_sh_base_far
                                : (g_sh_size > 512 ? 512 : 256);
            }
            g_ui_ov_mask |= 2;
        } else if (strcmp(k, "far_clip") == 0) {
            ui_save_fc_base();
            float fc = strtof(v, NULL);
            if (fc <= 0.0f) {
                g_far_clip  = g_fc_base_val;
                g_fog_on    = g_fc_base_fog_on;
                g_fog_start = g_fc_base_fog_start;
                g_fog_end   = g_fc_base_fog_end;
            } else {
                if (fc < 150.0f) fc = 150.0f;
                if (fc > 20000.0f) fc = 20000.0f;
                g_far_clip = fc;
                g_fog_on = 1;
                g_fog_end = fc * 0.96f;
                g_fog_start = fc * 0.42f;
                g_ui_ov_mask |= 4;
            }
        }
    }
    fclose(f);
    if (g_ui_ov_mask) g_ui_override = 1;
}

static void apply_pending_ui(void) {
    if (!__atomic_exchange_n(&g_ui_dirty, 0, __ATOMIC_ACQ_REL)) return;
    int m = __atomic_exchange_n(&g_pend_mask, 0, __ATOMIC_ACQ_REL);
    if (m & 8) {
        g_ui_ov_mask = 0;
        g_ui_override = 0;
        remove(UI_CFG_PATH);
        g_res_scale = 100;
        if (g_sh_base_saved) {
            g_shadow_mode = g_sh_base_mode;
            g_sh_size     = g_sh_base_size;
            g_sh_far_size = g_sh_base_far;
        } else {
            g_shadow_mode = g_base_sh_mode;
        }
        if (g_fc_base_saved) {
            g_far_clip  = g_fc_base_val;
            g_fog_on    = g_fc_base_fog_on;
            g_fog_start = g_fc_base_fog_start;
            g_fog_end   = g_fc_base_fog_end;
        } else {
            g_fog_on    = g_base_fog_on;
            g_fog_start = g_base_fog_start;
            g_fog_end   = g_base_fog_end;
            g_far_clip  = 0.0f;
        }
    }
    if (m & 1) {
        int r = __atomic_load_n(&g_pend_res, __ATOMIC_RELAXED);
        g_res_scale = r < 40 ? 40 : (r > 100 ? 100 : r);
        g_ui_ov_mask |= 1;
        g_ui_override = 1;
    }
    if (m & 2) {
        ui_save_sh_base();
        int sz = __atomic_load_n(&g_pend_sh, __ATOMIC_RELAXED);
        if (sz <= 0) {
            g_shadow_mode = 0;
        } else {
            if (sz < 256) sz = 256;
            if (sz > 2048) sz = 2048;
            g_shadow_mode = g_sh_base_mode > 0 ? g_sh_base_mode : 1;
            g_sh_size = sz;
            g_sh_far_size = (sz >= 1024 && g_sh_base_far > 512)
                            ? g_sh_base_far
                            : (sz > 512 ? 512 : 256);
        }
        g_ui_ov_mask |= 2;
        g_ui_override = 1;
    }
    if (m & 4) {
        ui_save_fc_base();
        float fc = u322f(__atomic_load_n(&g_pend_far, __ATOMIC_RELAXED));
        if (fc <= 0.0f) {
            g_far_clip  = g_fc_base_val;
            g_fog_on    = g_fc_base_fog_on;
            g_fog_start = g_fc_base_fog_start;
            g_fog_end   = g_fc_base_fog_end;
            g_ui_ov_mask &= ~4;
        } else {
            if (fc < 150.0f) fc = 150.0f;
            if (fc > 20000.0f) fc = 20000.0f;
            g_far_clip = fc;
            g_fog_on = 1;
            g_fog_end = fc * 0.96f;
            g_fog_start = fc * 0.42f;
            g_ui_ov_mask |= 4;
        }
        g_ui_override = (g_ui_ov_mask != 0);
    }
    __atomic_store_n(&g_mir_res, g_res_scale, __ATOMIC_RELEASE);
    __atomic_store_n(&g_mir_sh, g_shadow_mode > 0 ? g_sh_size : 0, __ATOMIC_RELEASE);
    __atomic_store_n(&g_mir_far, f2u32(g_far_clip), __ATOMIC_RELEASE);
    if (m & 7) save_ui_cfg();
    char um[128];
    snprintf(um, sizeof(um), "v3-ui res=%d sh=%d(m=%d) far=%.0f fog=%d(%.0f-%.0f)",
             g_res_scale, g_sh_size, g_shadow_mode, g_far_clip, g_fog_on, g_fog_start, g_fog_end);
    glog(um);
}

__attribute__((visibility("default"))) void tsagfx_set_res_scale(int pct) {
    if (pct < 40) pct = 40;
    if (pct > 100) pct = 100;
    __atomic_store_n(&g_pend_res, pct, __ATOMIC_RELEASE);
    __atomic_store_n(&g_mir_res, pct, __ATOMIC_RELEASE);
    __atomic_fetch_or(&g_pend_mask, 1, __ATOMIC_ACQ_REL);
    __atomic_store_n(&g_ui_dirty, 1, __ATOMIC_RELEASE);
}
__attribute__((visibility("default"))) int tsagfx_get_res_scale(void) {
    return __atomic_load_n(&g_mir_res, __ATOMIC_ACQUIRE);
}
__attribute__((visibility("default"))) void tsagfx_set_shadow_size(int sz) {
    if (sz > 0) { if (sz < 256) sz = 256; if (sz > 2048) sz = 2048; }
    else sz = 0;
    __atomic_store_n(&g_pend_sh, sz, __ATOMIC_RELEASE);
    __atomic_store_n(&g_mir_sh, sz, __ATOMIC_RELEASE);
    __atomic_fetch_or(&g_pend_mask, 2, __ATOMIC_ACQ_REL);
    __atomic_store_n(&g_ui_dirty, 1, __ATOMIC_RELEASE);
}
__attribute__((visibility("default"))) int tsagfx_get_shadow_size(void) {
    return __atomic_load_n(&g_mir_sh, __ATOMIC_ACQUIRE);
}
__attribute__((visibility("default"))) void tsagfx_set_far_clip(float dist) {
    if (dist > 0.0f) { if (dist < 150.0f) dist = 150.0f; if (dist > 20000.0f) dist = 20000.0f; }
    else dist = 0.0f;
    __atomic_store_n(&g_pend_far, f2u32(dist), __ATOMIC_RELEASE);
    __atomic_store_n(&g_mir_far, f2u32(dist), __ATOMIC_RELEASE);
    __atomic_fetch_or(&g_pend_mask, 4, __ATOMIC_ACQ_REL);
    __atomic_store_n(&g_ui_dirty, 1, __ATOMIC_RELEASE);
}
__attribute__((visibility("default"))) float tsagfx_get_far_clip(void) {
    return u322f(__atomic_load_n(&g_mir_far, __ATOMIC_ACQUIRE));
}
__attribute__((visibility("default"))) void tsagfx_reset_video(void) {
    __atomic_fetch_or(&g_pend_mask, 8, __ATOMIC_ACQ_REL);
    __atomic_store_n(&g_ui_dirty, 1, __ATOMIC_RELEASE);
}

static void load_cfg(void) {
    if (g_ui_override) return;
#if !GFX_USE_CFG_FILE
    if (!g_base_saved) {
        g_base_saved = 1;
        g_base_sh_mode = g_shadow_mode > 0 ? g_shadow_mode : 1;
        g_base_fog_on = g_fog_on;
        g_base_fog_start = g_fog_start;
        g_base_fog_end = g_fog_end;
        load_ui_cfg();
        if (g_res_scale < 40) g_res_scale = 40;
        if (g_res_scale > 100) g_res_scale = 100;
        __atomic_store_n(&g_mir_res, g_res_scale, __ATOMIC_RELEASE);
        __atomic_store_n(&g_mir_sh, g_shadow_mode > 0 ? g_sh_size : 0, __ATOMIC_RELEASE);
        __atomic_store_n(&g_mir_far, f2u32(g_far_clip), __ATOMIC_RELEASE);
    }
    return;
#else
    struct stat st;
    if (stat(CFG_PATH, &st) != 0) {
        if (!g_base_saved) {
            g_base_saved = 1;
            g_base_sh_mode = g_shadow_mode > 0 ? g_shadow_mode : 1;
            g_base_fog_on = g_fog_on;
            g_base_fog_start = g_fog_start;
            g_base_fog_end = g_fog_end;
            load_ui_cfg();
            if (g_res_scale < 40) g_res_scale = 40;
            if (g_res_scale > 100) g_res_scale = 100;
            __atomic_store_n(&g_mir_res, g_res_scale, __ATOMIC_RELEASE);
            __atomic_store_n(&g_mir_sh, g_shadow_mode > 0 ? g_sh_size : 0, __ATOMIC_RELEASE);
            __atomic_store_n(&g_mir_far, f2u32(g_far_clip), __ATOMIC_RELEASE);
        }
        return;
    }
    if (g_cfg_mtime != 0 && st.st_mtime == g_cfg_mtime) return;
    FILE *fp = fopen(CFG_PATH, "r");
    if (!fp) return;
    g_cfg_mtime = st.st_mtime;

    char line[256];
    while (fgets(line, sizeof(line), fp)) {
        char *p = trim_ws(line);
        if (!*p || *p == '#' || *p == ';') continue;
        char *eq = strchr(p, '=');
        if (!eq) continue;
        *eq = '\0';
        char *k = trim_ws(p);
        char *v = trim_ws(eq + 1);
        if (strcmp(k, "enabled") == 0) g_cfg_enabled = atoi(v) != 0;
        else if (strcmp(k, "dump") == 0) g_cfg_dump = atoi(v) != 0;
        else if (strcmp(k, "log") == 0) g_cfg_log = atoi(v) != 0;
        else if (strcmp(k, "shadow_mode") == 0) g_shadow_mode = atoi(v);
        else if (strcmp(k, "scene_depth_scale") == 0) g_scene_depth_scale = (atoi(v) >= 2) ? 2 : 1;
        else if (strcmp(k, "shadow_size") == 0) g_sh_size = atoi(v);
        else if (strcmp(k, "shadow_range") == 0) g_sh_range = strtof(v, NULL);
        else if (strcmp(k, "shadow_depth") == 0) g_sh_depth = strtof(v, NULL);
        else if (strcmp(k, "shadow_focus") == 0) g_sh_focus = strtof(v, NULL);
        else if (strcmp(k, "shadow_far_on") == 0) g_sh_far_on = atoi(v) != 0;
        else if (strcmp(k, "shadow_far_size") == 0) g_sh_far_size = atoi(v);
        else if (strcmp(k, "shadow_far_range") == 0) g_sh_far_range = strtof(v, NULL);
        else if (strcmp(k, "shadow_far_depth") == 0) g_sh_far_depth = strtof(v, NULL);
        else if (strcmp(k, "shadow_far_focus") == 0) g_sh_far_focus = strtof(v, NULL);
        else if (strcmp(k, "shadow_strength") == 0) g_sh_str = strtof(v, NULL);
        else if (strcmp(k, "shadow_tint") == 0) g_sh_tint = strtof(v, NULL);
        else if (strcmp(k, "shadow_lift") == 0) g_sh_lift = strtof(v, NULL);
        else if (strcmp(k, "shadow_bias") == 0) g_sh_bias = strtof(v, NULL);
        else if (strcmp(k, "shadow_bias_scale") == 0) g_sh_bias_scale = strtof(v, NULL);
        else if (strcmp(k, "shadow_normal_off") == 0) g_sh_normal_off = strtof(v, NULL);
        else if (strcmp(k, "shadow_poly_f") == 0) g_sh_poly_f = strtof(v, NULL);
        else if (strcmp(k, "shadow_poly_u") == 0) g_sh_poly_u = strtof(v, NULL);
        else if (strcmp(k, "shadow_pcf") == 0) g_sh_pcf = atoi(v);
        else if (strcmp(k, "shadow_cull") == 0) g_sh_cull = atoi(v);
        else if (strcmp(k, "shadow_skip_blend") == 0) g_sh_skip_blend = atoi(v) != 0;
        else if (strcmp(k, "shadow_cast_skin") == 0) g_sh_cast_skin = atoi(v) != 0;
        else if (strcmp(k, "shadow_cast_alpha") == 0) g_sh_cast_alpha = atoi(v) != 0;
        else if (strcmp(k, "shadow_skip_alpha_nocut") == 0) g_sh_skip_alpha_nocut = atoi(v) != 0;
        else if (strcmp(k, "shadow_alpha_cut") == 0) g_sh_alpha_cut = strtof(v, NULL);
        else if (strcmp(k, "shadow_fade_dist") == 0) g_sh_fade_dist = strtof(v, NULL);
        else if (strcmp(k, "ssao_on") == 0) g_ssao_on = atoi(v) != 0;
        else if (strcmp(k, "ssao_strength") == 0) g_ssao_str = strtof(v, NULL);
        else if (strcmp(k, "ssao_radius") == 0) g_ssao_rad = strtof(v, NULL);
        else if (strcmp(k, "bloom_on") == 0) g_bloom_on = atoi(v) != 0;
        else if (strcmp(k, "bloom_strength") == 0) g_bloom_str = strtof(v, NULL);
        else if (strcmp(k, "bloom_threshold") == 0) g_bloom_thresh = strtof(v, NULL);
        else if (strcmp(k, "bloom_knee") == 0) g_bloom_knee = strtof(v, NULL);
        else if (strcmp(k, "bloom_tight") == 0) g_bloom_tight = strtof(v, NULL);
        else if (strcmp(k, "godrays_on") == 0) g_godrays_on = atoi(v) != 0;
        else if (strcmp(k, "godrays_strength") == 0) g_godrays_str = strtof(v, NULL);
        else if (strcmp(k, "godrays_max_dist") == 0) g_gr_max_dist = strtof(v, NULL);
        else if (strcmp(k, "godrays_scatter") == 0) g_gr_scatter = strtof(v, NULL);
        else if (strcmp(k, "godrays_bias") == 0) g_gr_bias = strtof(v, NULL);
        else if (strcmp(k, "sun_on") == 0) g_sun_on = atoi(v) != 0;
        else if (strcmp(k, "sun_strength") == 0) g_sun_str = strtof(v, NULL);
        else if (strcmp(k, "refl_on") == 0) g_refl_on = atoi(v) != 0;
        else if (strcmp(k, "refl_strength") == 0) g_refl_str = strtof(v, NULL);
        else if (strcmp(k, "refl_spec") == 0) g_refl_spec = strtof(v, NULL);
        else if (strcmp(k, "refl_gloss") == 0) g_refl_gloss = strtof(v, NULL);
        else if (strcmp(k, "refl_dist") == 0) g_refl_dist = strtof(v, NULL);
        else if (strcmp(k, "refl_ssr") == 0) g_refl_ssr = atoi(v) != 0;
        else if (strcmp(k, "post_tonemap") == 0) g_post_tonemap = atoi(v) != 0;
        else if (strcmp(k, "post_exposure") == 0) g_post_exposure = strtof(v, NULL);
        else if (strcmp(k, "shadow_force_rgba") == 0) g_sh_force_rgba = atoi(v) != 0;
        else if (strcmp(k, "shadow_sun_auto") == 0) g_sh_sun_auto = atoi(v) != 0;
        else if (strcmp(k, "shadow_sun_flip") == 0) g_sh_sun_flip = atoi(v) != 0;
        else if (strcmp(k, "shadow_auto_flip_neg") == 0) g_sh_auto_flip_neg = atoi(v) != 0;
        else if (strcmp(k, "sun_x") == 0) g_sun_cfg[0] = strtof(v, NULL);
        else if (strcmp(k, "sun_y") == 0) g_sun_cfg[1] = strtof(v, NULL);
        else if (strcmp(k, "sun_z") == 0) g_sun_cfg[2] = strtof(v, NULL);
        else if (strcmp(k, "fog_on") == 0) g_fog_on = atoi(v) != 0;
        else if (strcmp(k, "fog_end") == 0) g_fog_end = strtof(v, NULL);
        else if (strcmp(k, "fog_start") == 0) g_fog_start = strtof(v, NULL);
        else if (strcmp(k, "fog_density") == 0) g_fog_density = strtof(v, NULL);
        else if (strcmp(k, "fog_curve") == 0) g_fog_curve = strtof(v, NULL);
        else if (strcmp(k, "fog_r") == 0) g_fog_r = strtof(v, NULL);
        else if (strcmp(k, "fog_g") == 0) g_fog_g = strtof(v, NULL);
        else if (strcmp(k, "fog_b") == 0) g_fog_b = strtof(v, NULL);
        else if (strcmp(k, "far_clip") == 0) g_far_clip = strtof(v, NULL);
        else if (strcmp(k, "res_scale") == 0) g_res_scale = atoi(v);
        else if (strcmp(k, "aniso") == 0) g_aniso = atoi(v);
        else if (strcmp(k, "highp_uv") == 0) g_highp_uv = atoi(v) != 0;
        else if (strcmp(k, "vsync") == 0) g_vsync = atoi(v);
    }
    fclose(fp);

    if (g_sh_size < 256) g_sh_size = 256;
    if (g_sh_size > 2048) g_sh_size = 2048;
    if (g_sh_far_size < 256) g_sh_far_size = 256;
    if (g_sh_far_size > 2048) g_sh_far_size = 2048;
    g_sh_range = gf_clamp(g_sh_range, 10.0f, 300.0f);
    g_sh_depth = gf_clamp(g_sh_depth, 40.0f, 1200.0f);
    g_sh_far_range = gf_clamp(g_sh_far_range, g_sh_range + 10.0f, 600.0f);
    g_sh_far_depth = gf_clamp(g_sh_far_depth, 60.0f, 2000.0f);
    g_sh_str = gf_clamp(g_sh_str, 0.0f, 0.92f);
    g_sh_tint = gf_clamp(g_sh_tint, 0.0f, 0.5f);
    g_sh_lift = gf_clamp(g_sh_lift, 0.0f, 0.5f);
    g_sh_bias = gf_clamp(g_sh_bias, 0.0001f, 0.02f);
    g_sh_bias_scale = gf_clamp(g_sh_bias_scale, 0.0f, 8.0f);
    g_sh_normal_off = gf_clamp(g_sh_normal_off, 0.0f, 0.8f);
    g_sh_alpha_cut = gf_clamp(g_sh_alpha_cut, 0.05f, 0.95f);
    g_sh_fade_dist = gf_clamp(g_sh_fade_dist, 20.0f, 1000.0f);
    g_bloom_str = gf_clamp(g_bloom_str, 0.0f, 1.5f);
    g_bloom_thresh = gf_clamp(g_bloom_thresh, 0.2f, 1.0f);
    g_bloom_knee = gf_clamp(g_bloom_knee, 0.05f, 0.6f);
    g_bloom_tight = gf_clamp(g_bloom_tight, 0.0f, 1.0f);
    g_godrays_str = gf_clamp(g_godrays_str, 0.0f, 1.5f);
    g_gr_max_dist = gf_clamp(g_gr_max_dist, 20.0f, 320.0f);
    g_gr_scatter  = gf_clamp(g_gr_scatter, 0.0f, 0.90f);
    g_gr_bias     = gf_clamp(g_gr_bias, 0.0001f, 0.02f);
    g_sun_str = gf_clamp(g_sun_str, 0.0f, 2.0f);
    g_refl_str = gf_clamp(g_refl_str, 0.0f, 1.0f);
    g_refl_spec = gf_clamp(g_refl_spec, 0.0f, 1.5f);
    g_refl_gloss = gf_clamp(g_refl_gloss, 0.0f, 1.0f);
    g_refl_dist = gf_clamp(g_refl_dist, 30.0f, 800.0f);
    g_post_exposure = gf_clamp(g_post_exposure, 0.7f, 1.5f);
    g_fog_start = gf_clamp(g_fog_start, 0.0f, 10000.0f);
    g_fog_end = gf_clamp(g_fog_end, g_fog_start + 1.0f, 20000.0f);
    g_fog_density = gf_clamp(g_fog_density, 0.0f, 1.0f);
    g_fog_curve = gf_clamp(g_fog_curve, 0.0f, 8.0f);
    g_fog_r = gf_clamp(g_fog_r, 0.0f, 1.0f);
    g_fog_g = gf_clamp(g_fog_g, 0.0f, 1.0f);
    g_fog_b = gf_clamp(g_fog_b, 0.0f, 1.0f);
    if (g_far_clip > 0.0f) g_far_clip = gf_clamp(g_far_clip, 150.0f, 20000.0f);
    if (g_sh_pcf != 1 && g_sh_pcf != 5 && g_sh_pcf != 9) g_sh_pcf = 5;
    if (g_sh_cull < 0 || g_sh_cull > 2) g_sh_cull = 1;
    if (!g_base_saved) {
        g_base_saved = 1;
        g_base_sh_mode = g_shadow_mode > 0 ? g_shadow_mode : 1;
        g_base_fog_on = g_fog_on;
        g_base_fog_start = g_fog_start;
        g_base_fog_end = g_fog_end;
        load_ui_cfg();
    }
    if (g_res_scale < 40) g_res_scale = 40;
    if (g_res_scale > 100) g_res_scale = 100;
    __atomic_store_n(&g_mir_res, g_res_scale, __ATOMIC_RELEASE);
    __atomic_store_n(&g_mir_sh, g_shadow_mode > 0 ? g_sh_size : 0, __ATOMIC_RELEASE);
    __atomic_store_n(&g_mir_far, f2u32(g_far_clip), __ATOMIC_RELEASE);
#endif
}

/* ---------- String helpers & read-only shader classification ---------- */

static int ci_has(const char *hay, const char *ndl) {
    if (!hay || !ndl || !*ndl) return 0;
    for (size_t i = 0; hay[i]; i++) {
        size_t j = 0;
        while (ndl[j] && hay[i + j]) {
            unsigned char a = (unsigned char)hay[i + j];
            unsigned char b = (unsigned char)ndl[j];
            if (a >= 'A' && a <= 'Z') a = (unsigned char)(a + 32);
            if (b >= 'A' && b <= 'Z') b = (unsigned char)(b + 32);
            if (a != b) break;
            j++;
        }
        if (!ndl[j]) return 1;
    }
    return 0;
}

static int ci_eq(const char *a, const char *b) {
    if (!a || !b) return 0;
    while (*a && *b) {
        unsigned char ca = (unsigned char)*a++;
        unsigned char cb = (unsigned char)*b++;
        if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca + 32);
        if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb + 32);
        if (ca != cb) return 0;
    }
    return *a == '\0' && *b == '\0';
}

static int is_world_vs(const char *n) {
    return strcmp(n, "default.vsh") == 0 ||
           strcmp(n, "notex.vsh") == 0 ||
           strcmp(n, "vsTrainzBumpMain.vsh") == 0 ||
           strcmp(n, "vsTrainzBumpGlossMain.vsh") == 0 ||
           strcmp(n, "vsTrainzBumpSpot.vsh") == 0 ||
           strcmp(n, "vsTrainzBumpGlossSpot.vsh") == 0 ||
           strcmp(n, "vsTrainzRustBumpGlossMain.vsh") == 0 ||
           strcmp(n, "vsTrainzRustBumpGlossSpot.vsh") == 0 ||
           strcmp(n, "vs3DCoreGLSLMaterial.vsh") == 0;
}

static int is_world_fs(const char *n) {
    return strcmp(n, "default.fsh") == 0 ||
           strcmp(n, "alphatest.fsh") == 0 ||
           strcmp(n, "notex.fsh") == 0 ||
           strcmp(n, "fsOneTexMaterial.fsh") == 0 ||
           strcmp(n, "fsGlossMaterial.fsh") == 0 ||
           strcmp(n, "fsTrainzBumpMain.fsh") == 0 ||
           strcmp(n, "fsTrainzBumpGlossMain.fsh") == 0 ||
           strcmp(n, "fsTrainzBumpSpot.fsh") == 0 ||
           strcmp(n, "fsTrainzBumpGlossSpot.fsh") == 0 ||
           strcmp(n, "fsTrainzRustBumpGlossMain.fsh") == 0 ||
           strcmp(n, "fsTrainzRustBumpGlossSpot.fsh") == 0;
}

static int match_name_list(const char *n, const char *const *list) {
    if (!n || !n[0] || !list) return 0;
    for (int i = 0; list[i] != NULL; i++) {
        if (ci_eq(n, list[i])) return 1;
    }
    return 0;
}

static int refl_classify_shader(const char *n, int is_ui, int is_sky, int has_cube) {
    if (is_ui || is_sky) return REFL_KIND_NONE;
    if (n && n[0]) {
        if (match_name_list(n, REFL_EXTRA_WATER_FS)) return REFL_KIND_WATER;
        if (match_name_list(n, REFL_EXTRA_GLASS_FS)) return REFL_KIND_GLASS;
        if (match_name_list(n, REFL_EXTRA_GLOSS_FS)) return REFL_KIND_GLOSS;

        if (strcmp(n, "fsTrainzRustBumpGlossMain.fsh") == 0 ||
            strcmp(n, "fsTrainzRustBumpGlossSpot.fsh") == 0)
            return REFL_KIND_RUST_GLOSS;

        if (strcmp(n, "fsGlossMaterial.fsh") == 0 ||
            strcmp(n, "fsTrainzBumpGlossMain.fsh") == 0 ||
            strcmp(n, "fsTrainzBumpGlossSpot.fsh") == 0 ||
            strcmp(n, "vsTrainzBumpGlossMain.vsh") == 0 ||
            strcmp(n, "vsTrainzBumpGlossSpot.vsh") == 0)
            return REFL_KIND_GLOSS;

        if (strcmp(n, "vsTrainzRustBumpGlossMain.vsh") == 0 ||
            strcmp(n, "vsTrainzRustBumpGlossSpot.vsh") == 0)
            return REFL_KIND_RUST_GLOSS;

        if (strcmp(n, "default.fsh") == 0 ||
            strcmp(n, "alphatest.fsh") == 0 ||
            strcmp(n, "notex.fsh") == 0 ||
            strcmp(n, "fsOneTexMaterial.fsh") == 0 ||
            strcmp(n, "fsTrainzBumpMain.fsh") == 0 ||
            strcmp(n, "fsTrainzBumpSpot.fsh") == 0)
            return REFL_KIND_NONE;

        if (ci_has(n, "water") || ci_has(n, "river") || ci_has(n, "lake") ||
            ci_has(n, "ocean") || ci_has(n, "pond") || ci_has(n, "sea") ||
            ci_has(n, "ripple") || ci_has(n, "wave"))
            return REFL_KIND_WATER;

        if (ci_has(n, "glass") || ci_has(n, "window") ||
            ci_has(n, "windscr") || ci_has(n, "mirror"))
            return REFL_KIND_GLASS;

        if (!ci_has(n, "grass") && !ci_has(n, "tree") && !ci_has(n, "leaf") &&
            !ci_has(n, "foliage") && !ci_has(n, "terrain") && !ci_has(n, "ground") &&
            !ci_has(n, "alpha") && !ci_has(n, "sky") && !ci_has(n, "cloud")) {
            if (ci_has(n, "gloss") || ci_has(n, "chrome") || ci_has(n, "envmap") ||
                ci_has(n, "reflect") || ci_has(n, "specular"))
                return REFL_KIND_GLOSS;
        }
    }
    if (has_cube) return REFL_KIND_GLOSS;
    return REFL_KIND_NONE;
}

#if DUMP_REFL_SHADERS
static void dump_refl_shader_ro(GLuint sh, const char *name, const char *src_txt, size_t len) {
    if (!src_txt || len == 0 || len > MAX_SH_BYTES) return;
    ensure_dir(BASE_DIR);
    ensure_dir(DUMP_DIR);
    char path[256];
    if (name && name[0]) {
        snprintf(path, sizeof(path), "%s/refl_sh_%u_%s", DUMP_DIR, (unsigned)sh, name);
    } else {
        snprintf(path, sizeof(path), "%s/refl_sh_%u.glsl", DUMP_DIR, (unsigned)sh);
    }
    FILE *fp = fopen(path, "wb");
    if (fp) {
        fwrite(src_txt, 1, len, fp);
        fclose(fp);
    }
}
#endif

static int is_ui_shader(const char *name, const char *src) {
    if (name && (strcmp(name, "vsDiUI.vsh") == 0 || strcmp(name, "fsDiUI.fsh") == 0)) return 1;
    if (src && (strstr(src, "fsDiUI") || strstr(src, "vsDiUI") ||
                strstr(src, "UIShader") || strstr(src, "uModernUiMode"))) return 1;
    return 0;
}

static void extract_shader_name(const char *src, char out[64]) {
    out[0] = '\0';
    if (!src) return;
    const char *p = src;
    int scan_lines = 0;
    while (*p && scan_lines < 6) {
        while (*p == ' ' || *p == '\t' || *p == '\r') p++;
        if (p[0] == '/' && p[1] == '/') {
            p += 2;
            while (*p == ' ' || *p == '\t') p++;
            char tok[96];
            size_t n = 0;
            while (*p && *p != '\n' && *p != '\r' && !isspace((unsigned char)*p) && n + 1 < sizeof(tok)) {
                tok[n++] = *p++;
            }
            tok[n] = '\0';
            const char *slash = strrchr(tok, '/');
            const char *bslash = strrchr(tok, '\\');
            const char *base = tok;
            if (slash && slash + 1 > base) base = slash + 1;
            if (bslash && bslash + 1 > base) base = bslash + 1;
            if (strstr(base, ".vsh") || strstr(base, ".fsh")) {
                strncpy(out, base, 63);
                out[63] = '\0';
                return;
            }
        }
        while (*p && *p != '\n') p++;
        if (*p == '\n') p++;
        scan_lines++;
    }
}

static int detect_negated_light_expr(const char *src) {
    if (!src) return 0;
    const char *p = src;
    while ((p = strstr(p, "mainLightDir")) != NULL) {
        const char *b = p;
        while (b > src && (b[-1] == ' ' || b[-1] == '\t')) b--;
        if (b > src && b[-1] == '-') {
            const char *bb = b - 1;
            while (bb > src && (bb[-1] == ' ' || bb[-1] == '\t')) bb--;
            if (bb == src || bb[-1] == '(' || bb[-1] == ',' || bb[-1] == '=' ||
                bb[-1] == '*' || bb[-1] == '+' || bb[-1] == '\n') {
                return 1;
            }
        }
        p += 12;
    }
    return 0;
}

static void dump_shader_ro(GLuint sh, const char *name, const char *src, size_t len) {
    if (!g_cfg_dump || !src || len == 0 || len > MAX_SH_BYTES) return;
    ensure_dir(BASE_DIR);
    ensure_dir(DUMP_DIR);
    char path[256];
    if (name && name[0]) {
        snprintf(path, sizeof(path), "%s/sh_%u_%s", DUMP_DIR, (unsigned)sh, name);
    } else {
        snprintf(path, sizeof(path), "%s/sh_%u.glsl", DUMP_DIR, (unsigned)sh);
    }
    FILE *fp = fopen(path, "wb");
    if (fp) {
        fwrite(src, 1, len, fp);
        fclose(fp);
    }
}

/* ---------- Shader / Program / Draw State ---------- */

struct ShaderRec {
    GLuint id;
    char   name[64];
    int    is_ui;
    int    is_sky;
    int    is_world;
    int    is_alpha;
    int    has_discard;
    int    has_skin_src;
    int    light_neg;
    int    has_cube;
    int    has_refl_kw;
    int    refl_kind;
};

struct ProgRec {
    GLuint id;
    int    linked;
    enum ProgRole role;
    int    is_ui;
    int    is_sky;
    int    is_skinned;
    int    light_neg;
    int    refl_kind;
    int    refl_logged;

    GLuint vs_id, fs_id;
    char   vs_name[64], fs_name[64];

    GLint  attr_pos;
    GLint  attr_uv;

    GLint  loc_mvp;
    GLint  loc_model;
    GLint  loc_vp;
    GLint  loc_mv;
    GLint  loc_proj;
    GLint  auto_mvp_loc;
    GLint  loc_main_light;
    int    light_prio;
    GLint  loc_diff;
    int    diff_unit;

    float  last_mvp[16];
    float  last_model[16];
    float  last_vp[16];
    float  last_mv[16];
    float  last_proj[16];
    int    has_mvp;
    int    has_model;
    int    has_vp;
    int    has_mv;
    int    has_proj;

    float  raw_light[3];
    int    has_raw_light;
};

struct AttrState {
    GLuint      vbo;
    GLint       size;
    GLenum      type;
    GLboolean   norm;
    GLsizei     stride;
    const void *ptr;
    int         enabled;
};

struct DrawRec {
    int         valid;
    GLuint      prog;
    enum ProgRole role;
    int         is_indexed;
    GLenum      mode;
    GLsizei     count;
    GLenum      idx_type;
    GLint       first;
    const void *indices;
    GLuint      ebo;

    struct AttrState pos;
    struct AttrState uv;
    int         has_uv;
    GLuint      diff_tex;

    float       raw_mvp[16];
    float       raw_light[3];
    int         has_light;
    int         light_neg;
    int         blend_on;
    int         depth_mask;
    int         refl_kind;
};

struct FrustumP {
    float fx, fy, cx, cy, p22, p23, near_z, far_z;
    int   valid;
};

struct SunVote {
    float view_dir[3];
    float raw_dir[3];
};

static struct ShaderRec g_sh_tab[SH_CAP];
static int              g_sh_cnt = 0;
static struct ProgRec   g_prog_tab[PROG_CAP];
static int              g_prog_cnt = 0;

static GLuint           g_cur_prog = 0;
static GLuint           g_cur_vbo = 0;
static GLuint           g_cur_ebo = 0;
static GLenum           g_active_tex = GL_TEXTURE0;
static GLuint           g_bound_tex[8];
static struct AttrState g_attr[MAX_ATTR];

static GLint   g_vp_x = 0, g_vp_y = 0, g_vp_w = 0, g_vp_h = 0;
static GLint   g_max_vp_w = 0, g_max_vp_h = 0;
static GLint   g_scene_vp[4] = {0, 0, 0, 0};
static int     g_scene_vp_valid = 0;
static int     g_blend = 0;
static int     g_depth_mask = 1;

static struct DrawRec g_rec[REC_CAP];
static int            g_rec_cnt = 0;
static int g_ds_ok, g_ds_inv, g_ds_vbo, g_ds_ebo, g_ds_skin, g_ds_bmask, g_ds_blend, g_ds_frust, g_ds_fx, g_ds_alp;
static int            g_world_draws = 0;
static int            g_frame_composited = 0;
static int            g_in_pass = 0;

static struct SunVote g_sun_votes[SUN_VOTE_CAP];
static int            g_sun_vote_cnt = 0;
static float          g_last_sun_view[3] = { 0.45f, 0.78f, 0.42f };
static float          g_last_sun_raw[3]  = { 0.0f, 0.0f, 0.0f };
static int            g_have_last_sun = 0;

static uint32_t g_frame_no = 0;
static uint32_t g_ui_triggers = 0;
static uint32_t g_swap_triggers = 0;
static uint32_t g_aniso_done[AF_BIT_WORDS];
static uint32_t g_aniso_near[AF_BIT_WORDS];
static int      g_af_inited = 0;
static int      g_af_ok = 0;
static float    g_af_eff = 1.0f;

static struct ShaderRec *shader_slot(GLuint id, int create) {
    if (!id) return NULL;
    for (int i = 0; i < g_sh_cnt; i++) {
        if (g_sh_tab[i].id == id) return &g_sh_tab[i];
    }
    if (!create) return NULL;
    int idx = (g_sh_cnt < SH_CAP) ? g_sh_cnt++ : (int)(id % SH_CAP);
    struct ShaderRec *sr = &g_sh_tab[idx];
    memset(sr, 0, sizeof(*sr));
    sr->id = id;
    return sr;
}

static struct ProgRec *prog_slot(GLuint id, int create) {
    if (!id) return NULL;
    for (int i = 0; i < g_prog_cnt; i++) {
        if (g_prog_tab[i].id == id) return &g_prog_tab[i];
    }
    if (!create) return NULL;
    int idx = (g_prog_cnt < PROG_CAP) ? g_prog_cnt++ : (int)(id % PROG_CAP);
    struct ProgRec *pr = &g_prog_tab[idx];
    memset(pr, 0, sizeof(*pr));
    pr->id = id;
    pr->attr_pos = -1;
    pr->attr_uv = -1;
    pr->loc_mvp = -1;
    pr->loc_model = -1;
    pr->loc_vp = -1;
    pr->loc_mv = -1;
    pr->loc_proj = -1;
    pr->auto_mvp_loc = -1;
    pr->loc_main_light = -1;
    pr->loc_diff = -1;
    pr->diff_unit = 0;
    return pr;
}

/* ---------- Matrix classification & exact P^-1 recovery ---------- */

static int is_ortho_matrix(const float m[16]) {
    float r3_len2 = m[3] * m[3] + m[7] * m[7] + m[11] * m[11];
    return (r3_len2 < 1e-6f) && (gf_abs(m[15]) > 0.2f);
}

static int extract_frustum_from_mvp(const float m[16], struct FrustumP *out, int strict_rigid) {
    float r0[3] = { m[0], m[4], m[8] };
    float r1[3] = { m[1], m[5], m[9] };
    float r2[3] = { m[2], m[6], m[10] };
    float r3[3] = { m[3], m[7], m[11] };
    float s2 = gf_dot3(r3, r3);
    if (s2 < 1e-6f || s2 > 1e6f) return 0;
    float s = gf_sqrt(s2);

    float cx = -gf_dot3(r0, r3) / s2;
    float cy = -gf_dot3(r1, r3) / s2;
    if (gf_abs(cx) > 0.5f || gf_abs(cy) > 0.5f) return 0;

    float p0[3] = { r0[0] + cx * r3[0], r0[1] + cx * r3[1], r0[2] + cx * r3[2] };
    float p1[3] = { r1[0] + cy * r3[0], r1[1] + cy * r3[1], r1[2] + cy * r3[2] };
    float l0 = gf_sqrt(gf_dot3(p0, p0));
    float l1 = gf_sqrt(gf_dot3(p1, p1));
    if (l0 < 1e-5f || l1 < 1e-5f) return 0;

    float fx = l0 / s;
    float fy = l1 / s;
    if (fx < 0.2f || fx > 12.0f || fy < 0.2f || fy > 12.0f) return 0;
    float aspect_f = fy / fx;
    if (aspect_f < 0.35f || aspect_f > 3.5f) return 0;

    if (strict_rigid) {
        float ortho_err = gf_abs(gf_dot3(p0, p1)) / (l0 * l1);
        if (ortho_err > 0.03f) return 0;
    }

    float p22 = -gf_dot3(r2, r3) / s2;
    float p23 = m[14] + p22 * m[15];
    if (p22 > -0.98f || p22 < -1.5f || p23 > -0.005f || p23 < -50.0f) return 0;

    float near_z = p23 / (p22 - 1.0f);
    float far_z  = p23 / (p22 + 1.0f);
    if (near_z < 0.01f || near_z > 15.0f || far_z < near_z * 8.0f || far_z > 50000.0f) return 0;

    if (out) {
        out->fx = fx; out->fy = fy; out->cx = cx; out->cy = cy;
        out->p22 = p22; out->p23 = p23;
        out->near_z = near_z; out->far_z = far_z;
        out->valid = 1;
    }
    return 1;
}

static void recover_vm_from_mvp(const float m[16], const struct FrustumP *p, float vm[16]) {
    float inv_fx = 1.0f / p->fx;
    float inv_fy = 1.0f / p->fy;
    for (int c = 0; c < 4; c++) {
        float m0 = m[c * 4 + 0];
        float m1 = m[c * 4 + 1];
        float m3 = m[c * 4 + 3];
        vm[c * 4 + 0] = (m0 + p->cx * m3) * inv_fx;
        vm[c * 4 + 1] = (m1 + p->cy * m3) * inv_fy;
        vm[c * 4 + 2] = -m3;
        vm[c * 4 + 3] = (c == 3) ? 1.0f : 0.0f;
    }
}

static void build_persp_from_frustum(const struct FrustumP *p, float out[16]) {
    memset(out, 0, 16 * sizeof(float));
    out[0]  = p->fx;
    out[5]  = p->fy;
    out[8]  = p->cx;
    out[9]  = p->cy;
    out[10] = p->p22;
    out[11] = -1.0f;
    out[14] = p->p23;
}

static int consensus_frustum(struct FrustumP *out) {
    struct FrustumP cands[64];
    int votes[64];
    int ncand = 0;

    memset(out, 0, sizeof(*out));
    for (int i = 0; i < g_rec_cnt; i++) {
        if (!g_rec[i].valid) continue;
        if (g_rec[i].blend_on && !g_rec[i].depth_mask) continue;
        struct FrustumP f;
        if (!extract_frustum_from_mvp(g_rec[i].raw_mvp, &f, 1)) continue;

        int matched = -1;
        for (int k = 0; k < ncand; k++) {
            float dfx = gf_abs(f.fx - cands[k].fx) / cands[k].fx;
            float dfy = gf_abs(f.fy - cands[k].fy) / cands[k].fy;
            float dn  = gf_abs(f.near_z - cands[k].near_z) / gf_max(cands[k].near_z, 0.05f);
            float df  = gf_abs(f.far_z - cands[k].far_z) / gf_max(cands[k].far_z, 10.0f);
            if (dfx < 0.02f && dfy < 0.02f && dn < 0.08f && df < 0.08f) {
                matched = k;
                break;
            }
        }
        if (matched >= 0) votes[matched]++;
        else if (ncand < 64) { cands[ncand] = f; votes[ncand] = 1; ncand++; }
    }
    if (ncand == 0) return 0;

    int best = 0;
    for (int k = 1; k < ncand; k++) {
        if (votes[k] > votes[best]) best = k;
    }
    *out = cands[best];
    out->valid = 1;
    return votes[best];
}

/* ---------- Sun direction consensus from mainLightDir ---------- */

static void try_add_sun_vote(const struct DrawRec *dr, const struct FrustumP *p) {
    if (!g_sh_sun_auto || !dr->has_light || g_sun_vote_cnt >= SUN_VOTE_CAP) return;

    float vm[16];
    recover_vm_from_mvp(dr->raw_mvp, p, vm);

    float c0[3] = { vm[0], vm[1], vm[2] };
    float c1[3] = { vm[4], vm[5], vm[6] };
    float c2[3] = { vm[8], vm[9], vm[10] };
    float lc0 = gf_dot3(c0, c0);
    float lc1 = gf_dot3(c1, c1);
    float lc2 = gf_dot3(c2, c2);
    float lmin = gf_min(lc0, gf_min(lc1, lc2));
    float lmax = gf_max(lc0, gf_max(lc1, lc2));
    if (lmin < 1e-6f || lmax > lmin * 2.25f) return;

    float lx = dr->raw_light[0];
    float ly = dr->raw_light[1];
    float lz = dr->raw_light[2];
    if (dr->light_neg) { lx = -lx; ly = -ly; lz = -lz; }

    float vdir[3] = {
        c0[0] * lx + c1[0] * ly + c2[0] * lz,
        c0[1] * lx + c1[1] * ly + c2[1] * lz,
        c0[2] * lx + c1[2] * ly + c2[2] * lz
    };
    if (!gf_norm3(vdir)) return;

    struct SunVote *sv = &g_sun_votes[g_sun_vote_cnt++];
    sv->view_dir[0] = vdir[0];
    sv->view_dir[1] = vdir[1];
    sv->view_dir[2] = vdir[2];
    sv->raw_dir[0] = lx;
    sv->raw_dir[1] = ly;
    sv->raw_dir[2] = lz;
}

static const char *resolve_sun_view(const struct FrustumP *p, float out_v[3], float out_raw[3]) {
    g_sun_vote_cnt = 0;
    if (g_sh_sun_auto) {
        for (int i = 0; i < g_rec_cnt && g_sun_vote_cnt < SUN_VOTE_CAP; i++) {
            const struct DrawRec *dr = &g_rec[i];
            if (!dr->valid || !dr->has_light) continue;
            struct FrustumP df;
            if (!extract_frustum_from_mvp(dr->raw_mvp, &df, 0)) continue;
            if (gf_abs(df.fx - p->fx) / p->fx > 0.08f) continue;
            try_add_sun_vote(dr, p);
        }
    }

    const char *src = "cfg";
    if (g_sun_vote_cnt > 0) {
        int best_idx = 0, best_cnt = 0;
        for (int i = 0; i < g_sun_vote_cnt; i++) {
            int cnt = 0;
            for (int j = 0; j < g_sun_vote_cnt; j++) {
                if (gf_dot3(g_sun_votes[i].view_dir, g_sun_votes[j].view_dir) > 0.94f) cnt++;
            }
            if (cnt > best_cnt) { best_cnt = cnt; best_idx = i; }
        }
        float acc_v[3] = {0.0f, 0.0f, 0.0f};
        float acc_r[3] = {0.0f, 0.0f, 0.0f};
        int used = 0;
        for (int j = 0; j < g_sun_vote_cnt; j++) {
            if (gf_dot3(g_sun_votes[best_idx].view_dir, g_sun_votes[j].view_dir) > 0.94f) {
                acc_v[0] += g_sun_votes[j].view_dir[0];
                acc_v[1] += g_sun_votes[j].view_dir[1];
                acc_v[2] += g_sun_votes[j].view_dir[2];
                acc_r[0] += g_sun_votes[j].raw_dir[0];
                acc_r[1] += g_sun_votes[j].raw_dir[1];
                acc_r[2] += g_sun_votes[j].raw_dir[2];
                used++;
            }
        }
        if (used > 0 && gf_norm3(acc_v)) {
            memcpy(out_v, acc_v, sizeof(acc_v));
            out_raw[0] = acc_r[0] / (float)used;
            out_raw[1] = acc_r[1] / (float)used;
            out_raw[2] = acc_r[2] / (float)used;
            memcpy(g_last_sun_view, out_v, sizeof(g_last_sun_view));
            memcpy(g_last_sun_raw, out_raw, sizeof(g_last_sun_raw));
            g_have_last_sun = 1;
            src = "mainLightDir";
        }
    }

    if (strcmp(src, "cfg") == 0) {
        if (g_sh_sun_auto && g_have_last_sun) {
            memcpy(out_v, g_last_sun_view, sizeof(g_last_sun_view));
            memcpy(out_raw, g_last_sun_raw, sizeof(g_last_sun_raw));
            src = "lastLight";
        } else {
            out_v[0] = g_sun_cfg[0]; out_v[1] = g_sun_cfg[1]; out_v[2] = g_sun_cfg[2];
            if (!gf_norm3(out_v)) { out_v[0] = 0.45f; out_v[1] = 0.78f; out_v[2] = 0.42f; gf_norm3(out_v); }
            memcpy(out_raw, out_v, sizeof(g_last_sun_raw));
        }
    }

    int do_flip = (g_sh_sun_flip != 0) ^ (g_sh_auto_flip_neg && out_raw[2] < -0.10f);
    if (do_flip) {
        out_v[0] = -out_v[0]; out_v[1] = -out_v[1]; out_v[2] = -out_v[2];
    }
    return src;
}

/* ---------- Internal GLSL Shaders (Trainz shaders stay untouched) ---------- */

static const char *VS_DEPTH_SOLID =
    "attribute vec4 aPos;\n"
    "uniform mat4 uMVP;\n"
    "void main() {\n"
    "    gl_Position = uMVP * aPos;\n"
    "}\n";

static const char *FS_DEPTH_HW =
    "#ifdef GL_FRAGMENT_PRECISION_HIGH\n"
    "precision highp float;\n"
    "#else\n"
    "precision mediump float;\n"
    "#endif\n"
    "void main() {\n"
    "    gl_FragColor = vec4(1.0);\n"
    "}\n";

static const char *FS_DEPTH_RGB24 =
    "#ifdef GL_FRAGMENT_PRECISION_HIGH\n"
    "precision highp float;\n"
    "#else\n"
    "precision mediump float;\n"
    "#endif\n"
    "vec4 packDepth24(float v) {\n"
    "    v = clamp(v, 0.0, 0.999999);\n"
    "    vec3 enc = fract(vec3(1.0, 255.0, 65025.0) * v);\n"
    "    enc -= enc.yzz * vec3(1.0/255.0, 1.0/255.0, 0.0);\n"
    "    return vec4(enc, 1.0);\n"
    "}\n"
    "void main() {\n"
    "    gl_FragColor = packDepth24(gl_FragCoord.z);\n"
    "}\n";

static const char *VS_DEPTH_ALPHA =
    "attribute vec4 aPos;\n"
    "attribute vec2 aUV;\n"
    "uniform mat4 uMVP;\n"
    "varying vec2 vUV;\n"
    "void main() {\n"
    "    vUV = aUV;\n"
    "    gl_Position = uMVP * aPos;\n"
    "}\n";

static const char *FS_DEPTH_ALPHA_HW =
    "#ifdef GL_FRAGMENT_PRECISION_HIGH\n"
    "precision highp float;\n"
    "#else\n"
    "precision mediump float;\n"
    "#endif\n"
    "uniform sampler2D uTex;\n"
    "uniform float uAlphaCut;\n"
    "varying vec2 vUV;\n"
    "void main() {\n"
    "    if (texture2D(uTex, vUV).a < uAlphaCut) discard;\n"
    "    gl_FragColor = vec4(1.0);\n"
    "}\n";

static const char *FS_DEPTH_ALPHA_RGB24 =
    "#ifdef GL_FRAGMENT_PRECISION_HIGH\n"
    "precision highp float;\n"
    "#else\n"
    "precision mediump float;\n"
    "#endif\n"
    "uniform sampler2D uTex;\n"
    "uniform float uAlphaCut;\n"
    "varying vec2 vUV;\n"
    "vec4 packDepth24(float v) {\n"
    "    v = clamp(v, 0.0, 0.999999);\n"
    "    vec3 enc = fract(vec3(1.0, 255.0, 65025.0) * v);\n"
    "    enc -= enc.yzz * vec3(1.0/255.0, 1.0/255.0, 0.0);\n"
    "    return vec4(enc, 1.0);\n"
    "}\n"
    "void main() {\n"
    "    if (texture2D(uTex, vUV).a < uAlphaCut) discard;\n"
    "    gl_FragColor = packDepth24(gl_FragCoord.z);\n"
    "}\n";

static const char *VS_COMP =
    "attribute vec2 aPos;\n"
    "varying vec2 vUV;\n"
    "void main() {\n"
    "    vUV = aPos * 0.5 + 0.5;\n"
    "    gl_Position = vec4(aPos, 0.0, 1.0);\n"
    "}\n";

static const char *FS_FOG =
    "#ifdef GL_FRAGMENT_PRECISION_HIGH\n"
    "precision highp float;\n"
    "#else\n"
    "precision mediump float;\n"
    "#endif\n"
    "uniform sampler2D uSceneDepth;\n"
    "uniform vec2  uProjZ;\n"
    "uniform vec4  uFogRange;\n"
    "uniform vec4  uFogColor;\n"
    "varying vec2  vUV;\n"
    "\n"
    "float unpack24(vec4 c) {\n"
    "    return dot(c.rgb, vec3(1.0, 1.0/255.0, 1.0/65025.0));\n"
    "}\n"
    "void main() {\n"
    "    vec4 s = texture2D(uSceneDepth, vUV);\n"
    "    float d = (uFogColor.a > 0.5) ? unpack24(s) : s.r;\n"
    "    if (d >= 0.99999) { gl_FragColor = vec4(0.0); return; }\n"
    "    float z_ndc = d * 2.0 - 1.0;\n"
    "    float z_view = -uProjZ.y / min(z_ndc + uProjZ.x, -1e-5);\n"
    "    float z_dist = max(-z_view, 0.01);\n"
    "    float fD = clamp((z_dist - uFogRange.x) * uFogRange.y, 0.0, 1.0);\n"
    "    if (fD <= 0.0) { gl_FragColor = vec4(0.0); return; }\n"
    "    float k = uFogRange.w;\n"
    "    float fT = (k > 0.05) ? ((1.0 - exp(-fD * k)) / max(1.0 - exp(-k), 1e-4)) : (fD * fD * (3.0 - 2.0 * fD));\n"
    "    float fA = clamp(fT * uFogRange.z, 0.0, 1.0);\n"
    "    gl_FragColor = vec4(uFogColor.rgb, fA);\n"
    "}\n";

static const char *FS_COMP =
    "#ifdef GL_FRAGMENT_PRECISION_HIGH\n"
    "precision highp float;\n"
    "#else\n"
    "precision mediump float;\n"
    "#endif\n"
    "uniform sampler2D uSceneDepth;\n"
    "uniform sampler2D uShadowNear;\n"
    "uniform sampler2D uShadowFar;\n"
    "uniform mat4  uToShadowNear;\n"
    "uniform mat4  uToShadowFar;\n"
    "uniform vec4  uProjParams;\n"
    "uniform vec2  uProjZ;\n"
    "uniform vec3  uSunDirView;\n"
    "uniform vec2  uSceneTexel;\n"
    "uniform vec2  uShTexel;\n"
    "uniform vec4  uShParams;\n"
    "uniform vec4  uShOpts;\n"
    "uniform vec4  uShExtras;\n"
    "uniform vec3  uSsao;\n"
    "varying vec2  vUV;\n"
    "\n"
    "float unpack24(vec4 c) {\n"
    "    return dot(c.rgb, vec3(1.0, 1.0/255.0, 1.0/65025.0));\n"
    "}\n"
    "float readSceneD(vec2 uv) {\n"
    "    vec4 s = texture2D(uSceneDepth, uv);\n"
    "    return (uShOpts.z > 0.5) ? unpack24(s) : s.r;\n"
    "}\n"
    "float readShNear(vec2 uv) {\n"
    "    vec4 s = texture2D(uShadowNear, uv);\n"
    "    return (uShOpts.w > 0.5) ? unpack24(s) : s.r;\n"
    "}\n"
    "float readShFar(vec2 uv) {\n"
    "    vec4 s = texture2D(uShadowFar, uv);\n"
    "    return (uShOpts.w > 0.5) ? unpack24(s) : s.r;\n"
    "}\n"
    "vec3 reconViewPos(vec2 uv, float d) {\n"
    "    float z_ndc = d * 2.0 - 1.0;\n"
    "    float z_view = -uProjZ.y / min(z_ndc + uProjZ.x, -1e-5);\n"
    "    float z_dist = max(-z_view, 0.01);\n"
    "    vec2 ndc = uv * 2.0 - 1.0;\n"
    "    vec3 ray = vec3((ndc.x + uProjParams.z) / uProjParams.x,\n"
    "                    (ndc.y + uProjParams.w) / uProjParams.y, -1.0);\n"
    "    return ray * z_dist;\n"
    "}\n"
    "float ssaoTap(vec2 uv, vec3 pV, vec3 nV, float R) {\n"
    "    vec2 sUV = clamp(uv, vec2(0.001), vec2(0.999));\n"
    "    float dS = readSceneD(sUV);\n"
    "    if (dS <= 0.0001 || dS >= 0.9998) return 0.0;\n"
    "    vec3 v = reconViewPos(sUV, dS) - pV;\n"
    "    float distS = length(v);\n"
    "    float vn = dot(v, nV) / max(distS, 0.001);\n"
    "    float rc = 1.0 - smoothstep(R * 0.5, R * 2.0, distS);\n"
    "    return max(0.0, vn - 0.14) * rc;\n"
    "}\n"
    "float sampleShadowPCF(int isFar, vec3 coord, float bias) {\n"
    "    float texel = (isFar == 1) ? uShTexel.y : uShTexel.x;\n"
    "    float ref = coord.z - bias;\n"
    "    float d0 = (isFar == 1) ? readShFar(coord.xy) : readShNear(coord.xy);\n"
    "    float vis = (d0 >= ref) ? 1.0 : 0.0;\n"
    "    if (uShOpts.y < 2.0) return vis;\n"
    "    float s = texel * 1.35;\n"
    "    float d1 = (isFar == 1) ? readShFar(coord.xy + vec2( s,  0.4*s)) : readShNear(coord.xy + vec2( s,  0.4*s));\n"
    "    float d2 = (isFar == 1) ? readShFar(coord.xy + vec2(-s, -0.4*s)) : readShNear(coord.xy + vec2(-s, -0.4*s));\n"
    "    float d3 = (isFar == 1) ? readShFar(coord.xy + vec2(-0.4*s,  s)) : readShNear(coord.xy + vec2(-0.4*s,  s));\n"
    "    float d4 = (isFar == 1) ? readShFar(coord.xy + vec2( 0.4*s, -s)) : readShNear(coord.xy + vec2( 0.4*s, -s));\n"
    "    vis += (d1 >= ref) ? 1.0 : 0.0;\n"
    "    vis += (d2 >= ref) ? 1.0 : 0.0;\n"
    "    vis += (d3 >= ref) ? 1.0 : 0.0;\n"
    "    vis += (d4 >= ref) ? 1.0 : 0.0;\n"
    "    if (uShOpts.y < 7.0) return vis * 0.2;\n"
    "    float c = texel * 1.9;\n"
    "    float d5 = (isFar == 1) ? readShFar(coord.xy + vec2( c,  c)) : readShNear(coord.xy + vec2( c,  c));\n"
    "    float d6 = (isFar == 1) ? readShFar(coord.xy + vec2(-c,  c)) : readShNear(coord.xy + vec2(-c,  c));\n"
    "    float d7 = (isFar == 1) ? readShFar(coord.xy + vec2( c, -c)) : readShNear(coord.xy + vec2( c, -c));\n"
    "    float d8 = (isFar == 1) ? readShFar(coord.xy + vec2(-c, -c)) : readShNear(coord.xy + vec2(-c, -c));\n"
    "    vis += (d5 >= ref) ? 1.0 : 0.0;\n"
    "    vis += (d6 >= ref) ? 1.0 : 0.0;\n"
    "    vis += (d7 >= ref) ? 1.0 : 0.0;\n"
    "    vis += (d8 >= ref) ? 1.0 : 0.0;\n"
    "    return vis * (1.0 / 9.0);\n"
    "}\n"
    "void main() {\n"
    "    float d = readSceneD(vUV);\n"
    "    if (d >= 0.99985) { gl_FragColor = vec4(1.0); return; }\n"
    "    vec3 pV = reconViewPos(vUV, d);\n"
    "    float dist = length(pV);\n"
    "    if (dist > uShExtras.z) { gl_FragColor = vec4(1.0); return; }\n"
    "    float dL = readSceneD(vUV - vec2(uSceneTexel.x, 0.0));\n"
    "    float dR = readSceneD(vUV + vec2(uSceneTexel.x, 0.0));\n"
    "    float dD = readSceneD(vUV - vec2(0.0, uSceneTexel.y));\n"
    "    float dU = readSceneD(vUV + vec2(0.0, uSceneTexel.y));\n"
    "    vec3 pL = reconViewPos(vUV - vec2(uSceneTexel.x, 0.0), dL);\n"
    "    vec3 pR = reconViewPos(vUV + vec2(uSceneTexel.x, 0.0), dR);\n"
    "    vec3 pD = reconViewPos(vUV - vec2(0.0, uSceneTexel.y), dD);\n"
    "    vec3 pU = reconViewPos(vUV + vec2(0.0, uSceneTexel.y), dU);\n"
    "    vec3 dx = (abs(pR.z - pV.z) < abs(pV.z - pL.z)) ? (pR - pV) : (pV - pL);\n"
    "    vec3 dy = (abs(pU.z - pV.z) < abs(pV.z - pD.z)) ? (pU - pV) : (pV - pD);\n"
    "    float maxJump = max(max(length(dx), length(dy)), 0.001);\n"
    "    vec3 nRaw = cross(dx, dy);\n"
    "    float nLen = length(nRaw);\n"
    "    vec3 nV = (nLen > 1e-6) ? (nRaw / nLen) : vec3(0.0, 0.0, 1.0);\n"
    "    float ndotl = dot(nV, uSunDirView);\n"
    "    float edgeKeep = smoothstep(0.35, 1.2, maxJump / max(dist * 0.02, 0.08));\n"
    "    float rawFace = smoothstep(-0.08, 0.22, ndotl);\n"
    "    float minFace = 1.0 - smoothstep(4.0, 7.0, dist);\n"
    "    float faceFade = max(max(rawFace, edgeKeep), minFace);\n"
    "    float slope = clamp(1.0 - max(ndotl, 0.0), 0.0, 1.0);\n"
    "    float dK = smoothstep(4.0, 28.0, dist);\n"
    "    float biasBase = uShParams.y * (0.65 + slope * uShParams.z);\n"
    "    float biasN = biasBase * mix(0.20, 1.0, dK);\n"
    "    float biasF = biasBase * 1.45;\n"
    "    vec3 pOff = pV + nV * (uShParams.w * (0.4 + 0.6 * slope) * mix(0.20, 1.0, dK));\n"
    "    vec4 scN4 = uToShadowNear * vec4(pOff, 1.0);\n"
    "    vec3 scN = (scN4.xyz / scN4.w) * 0.5 + 0.5;\n"
    "    float edgeN = min(min(scN.x, 1.0 - scN.x), min(scN.y, 1.0 - scN.y));\n"
    "    float wN = (scN.z > 0.001 && scN.z < 0.999) ? smoothstep(0.004, 0.065, edgeN) : 0.0;\n"
    "    float vis = 1.0;\n"
    "    if (wN > 0.999) {\n"
    "        vis = sampleShadowPCF(0, scN, biasN);\n"
    "    } else {\n"
    "        float vN = (wN > 0.001) ? sampleShadowPCF(0, scN, biasN) : 1.0;\n"
    "        float vF = 1.0;\n"
    "        if (uShOpts.x > 0.5) {\n"
    "            vec4 scF4 = uToShadowFar * vec4(pOff, 1.0);\n"
    "            vec3 scF = (scF4.xyz / scF4.w) * 0.5 + 0.5;\n"
    "            float edgeF = min(min(scF.x, 1.0 - scF.x), min(scF.y, 1.0 - scF.y));\n"
    "            float wF = (scF.z > 0.001 && scF.z < 0.999) ? smoothstep(0.004, 0.08, edgeF) : 0.0;\n"
    "            if (wF > 0.001) vF = mix(1.0, sampleShadowPCF(1, scF, biasF), wF);\n"
    "        }\n"
    "        vis = mix(vF, vN, wN);\n"
    "    }\n"
    "    float distFade = 1.0 - smoothstep(uShExtras.z * 0.72, uShExtras.z, dist);\n"
    "    float shadowAmt = (1.0 - vis) * faceFade * distFade;\n"
    "    if (uShExtras.w > 1.5) {\n"
    "        gl_FragColor = vec4(vec3(1.0 - shadowAmt * 0.85, 1.0 - shadowAmt * 0.25, 1.0 - shadowAmt * 0.25), 1.0);\n"
    "        return;\n"
    "    }\n"
    "    float s = clamp(shadowAmt * uShParams.x * (1.0 - uShExtras.y), 0.0, 0.92);\n"
    "    float t = uShExtras.x;\n"
    "    vec3 mul = vec3(1.0 - s * (1.0 + t * 0.6),\n"
    "                    1.0 - s * (1.0 + t * 0.1),\n"
    "                    1.0 - s * max(1.0 - t * 1.1, 0.35));\n"
    "    if (uSsao.x > 0.5 && uSsao.y > 0.001 && dist < 105.0) {\n"
    "        float R = uSsao.z;\n"
    "        vec2 uvR = clamp(R * 0.5 * abs(uProjParams.xy) / max(-pV.z, 0.25), uSceneTexel * 2.0, vec2(0.035));\n"
    "        vec2 uvH = uvR * 0.55;\n"
    "        vec2 uvD = uvR * 0.7071;\n"
    "        float occ = 0.0;\n"
    "        occ += ssaoTap(vUV + vec2( uvH.x, 0.0), pV, nV, R);\n"
    "        occ += ssaoTap(vUV + vec2(-uvH.x, 0.0), pV, nV, R);\n"
    "        occ += ssaoTap(vUV + vec2(0.0,  uvH.y), pV, nV, R);\n"
    "        occ += ssaoTap(vUV + vec2(0.0, -uvH.y), pV, nV, R);\n"
    "        occ += ssaoTap(vUV + vec2( uvD.x,  uvD.y), pV, nV, R);\n"
    "        occ += ssaoTap(vUV + vec2(-uvD.x,  uvD.y), pV, nV, R);\n"
    "        occ += ssaoTap(vUV + vec2( uvD.x, -uvD.y), pV, nV, R);\n"
    "        occ += ssaoTap(vUV + vec2(-uvD.x, -uvD.y), pV, nV, R);\n"
    "        float aoFade = (1.0 - smoothstep(55.0, 105.0, dist)) * distFade;\n"
    "        float ao = clamp(1.0 - (occ * 0.30) * uSsao.y * aoFade, 0.25, 1.0);\n"
    "        mul *= mix(1.0, ao, 1.0 - s * 0.45);\n"
    "    }\n"
    "    gl_FragColor = vec4(clamp(mul, 0.08, 1.0), 1.0);\n"
    "}\n";

static const char *FS_BLOOM_EXT =
    "#ifdef GL_FRAGMENT_PRECISION_HIGH\n"
    "precision highp float;\n"
    "#else\n"
    "precision mediump float;\n"
    "#endif\n"
    "uniform sampler2D uTex;\n"
    "uniform vec2 uTexel;\n"
    "uniform vec4 uParams;\n"
    "varying vec2 vUV;\n"
    "void main() {\n"
    "    vec3 c = texture2D(uTex, vUV + vec2(-uTexel.x, -uTexel.y)).rgb;\n"
    "    c += texture2D(uTex, vUV + vec2( uTexel.x, -uTexel.y)).rgb;\n"
    "    c += texture2D(uTex, vUV + vec2(-uTexel.x,  uTexel.y)).rgb;\n"
    "    c += texture2D(uTex, vUV + vec2( uTexel.x,  uTexel.y)).rgb;\n"
    "    c *= 0.25;\n"
    "    float br = max(dot(c, vec3(0.2126, 0.7152, 0.0722)), max(c.r, max(c.g, c.b)) * 0.85);\n"
    "    float knee = max(uParams.y, 0.001);\n"
    "    float soft = clamp(br - uParams.x + knee, 0.0, 2.0 * knee);\n"
    "    soft = (soft * soft) / (4.0 * knee + 1e-4);\n"
    "    float contrib = max(soft, br - uParams.x) / max(br, 1e-4);\n"
    "    contrib = min(contrib, uParams.z);\n"
    "    gl_FragColor = vec4(max(c * contrib, vec3(0.0)), 1.0);\n"
    "}\n";

static const char *FS_BLUR_KAWASE =
    "#ifdef GL_FRAGMENT_PRECISION_HIGH\n"
    "precision highp float;\n"
    "#else\n"
    "precision mediump float;\n"
    "#endif\n"
    "uniform sampler2D uTex;\n"
    "uniform vec2 uOffset;\n"
    "varying vec2 vUV;\n"
    "void main() {\n"
    "    vec3 c = texture2D(uTex, vUV).rgb * 0.25;\n"
    "    c += texture2D(uTex, vUV + vec2( uOffset.x,  uOffset.y)).rgb * 0.1875;\n"
    "    c += texture2D(uTex, vUV + vec2(-uOffset.x,  uOffset.y)).rgb * 0.1875;\n"
    "    c += texture2D(uTex, vUV + vec2( uOffset.x, -uOffset.y)).rgb * 0.1875;\n"
    "    c += texture2D(uTex, vUV + vec2(-uOffset.x, -uOffset.y)).rgb * 0.1875;\n"
    "    gl_FragColor = vec4(c, 1.0);\n"
    "}\n";

static const char *FS_GODRAYS =
    "#ifdef GL_FRAGMENT_PRECISION_HIGH\n"
    "precision highp float;\n"
    "#else\n"
    "precision mediump float;\n"
    "#endif\n"
    "uniform sampler2D uSceneDepth;\n"
    "uniform sampler2D uShadowNear;\n"
    "uniform sampler2D uShadowFar;\n"
    "uniform mat4  uToShadowNear;\n"
    "uniform mat4  uToShadowFar;\n"
    "uniform vec4  uProjParams;\n"
    "uniform vec2  uProjZ;\n"
    "uniform vec3  uSunDirView;\n"
    "uniform vec4  uShOpts;\n"
    "uniform vec4  uGrParams;\n"
    "varying vec2  vUV;\n"
    "float unpack24(vec4 c) {\n"
    "    return dot(c.rgb, vec3(1.0, 1.0/255.0, 1.0/65025.0));\n"
    "}\n"
    "float readSceneD(vec2 uv) {\n"
    "    vec4 s = texture2D(uSceneDepth, clamp(uv, vec2(0.001), vec2(0.999)));\n"
    "    return (uShOpts.z > 0.5) ? unpack24(s) : s.r;\n"
    "}\n"
    "float readShNear(vec2 uv) {\n"
    "    vec4 s = texture2D(uShadowNear, uv);\n"
    "    return (uShOpts.w > 0.5) ? unpack24(s) : s.r;\n"
    "}\n"
    "float readShFar(vec2 uv) {\n"
    "    vec4 s = texture2D(uShadowFar, uv);\n"
    "    return (uShOpts.w > 0.5) ? unpack24(s) : s.r;\n"
    "}\n"
    "vec3 reconViewPos(vec2 uv, float d) {\n"
    "    float z_ndc = d * 2.0 - 1.0;\n"
    "    float z_view = -uProjZ.y / min(z_ndc + uProjZ.x, -1e-5);\n"
    "    float z_dist = max(-z_view, 0.01);\n"
    "    vec2 ndc = uv * 2.0 - 1.0;\n"
    "    vec3 ray = vec3((ndc.x + uProjParams.z) / uProjParams.x,\n"
    "                    (ndc.y + uProjParams.w) / uProjParams.y, -1.0);\n"
    "    return ray * z_dist;\n"
    "}\n"
    "float ign(vec2 px) {\n"
    "    return fract(52.9829189 * fract(dot(px, vec2(0.06711056, 0.00583715))));\n"
    "}\n"
    "float sampleShadowLit(vec3 pV, float bias) {\n"
    "    vec4 scN4 = uToShadowNear * vec4(pV, 1.0);\n"
    "    vec3 scN = (scN4.xyz / max(scN4.w, 1e-5)) * 0.5 + 0.5;\n"
    "    if (scN.x > 0.004 && scN.x < 0.996 && scN.y > 0.004 && scN.y < 0.996 &&\n"
    "        scN.z > 0.001 && scN.z < 0.999) {\n"
    "        return (readShNear(scN.xy) >= scN.z - bias) ? 1.0 : 0.0;\n"
    "    }\n"
    "    if (uShOpts.x > 0.5) {\n"
    "        vec4 scF4 = uToShadowFar * vec4(pV, 1.0);\n"
    "        vec3 scF = (scF4.xyz / max(scF4.w, 1e-5)) * 0.5 + 0.5;\n"
    "        if (scF.x > 0.004 && scF.x < 0.996 && scF.y > 0.004 && scF.y < 0.996 &&\n"
    "            scF.z > 0.001 && scF.z < 0.999) {\n"
    "            return (readShFar(scF.xy) >= scF.z - bias * 1.6) ? 1.0 : 0.0;\n"
    "        }\n"
    "    }\n"
    "    return 0.0;\n"
    "}\n"
    "void main() {\n"
    "    float d = readSceneD(vUV);\n"
    "    float maxDist = max(uGrParams.x, 10.0);\n"
    "    vec3 rayDir;\n"
    "    float marchDist;\n"
    "    if (d >= 0.99985) {\n"
    "        vec2 ndc = vUV * 2.0 - 1.0;\n"
    "        rayDir = normalize(vec3((ndc.x + uProjParams.z) / max(uProjParams.x, 0.01),\n"
    "                                (ndc.y + uProjParams.w) / max(uProjParams.y, 0.01), -1.0));\n"
    "        marchDist = maxDist;\n"
    "    } else {\n"
    "        vec3 pV = reconViewPos(vUV, d);\n"
    "        marchDist = min(length(pV), maxDist);\n"
    "        rayDir = normalize(pV);\n"
    "    }\n"
    "    const int STEPS = 12;\n"
    "    float dt = marchDist / float(STEPS);\n"
    "    float jitter = ign(gl_FragCoord.xy);\n"
    "    float litAcc = 0.0;\n"
    "    float bias = uGrParams.z;\n"
    "    for (int i = 0; i < STEPS; i++) {\n"
    "        float t = (float(i) + jitter) * dt;\n"
    "        vec3 pS = rayDir * t;\n"
    "        float distFade = 1.0 - smoothstep(maxDist * 0.65, maxDist, t);\n"
    "        litAcc += sampleShadowLit(pS, bias) * distFade;\n"
    "    }\n"
    "    float trans = litAcc / float(STEPS);\n"
    "    float g = clamp(uGrParams.y, 0.0, 0.90);\n"
    "    float g2 = g * g;\n"
    "    float cosT = dot(rayDir, normalize(uSunDirView));\n"
    "    float hg = (1.0 - g2) / (4.0 * 3.14159265 * pow(max(1.0 + g2 - 2.0 * g * cosT, 0.05), 1.5));\n"
    "    float phase = clamp(hg * 0.55, 0.08, 1.0);\n"
    "    float distWeight = smoothstep(2.0, max(maxDist * 0.35, 8.0), marchDist);\n"
    "    float outV = clamp(trans * phase * distWeight, 0.0, 1.0);\n"
    "    gl_FragColor = vec4(0.0, outV, 0.0, 1.0);\n"
    "}\n";

static const char *FS_GR_OCC =
    "#ifdef GL_FRAGMENT_PRECISION_HIGH\n"
    "precision highp float;\n"
    "#else\n"
    "precision mediump float;\n"
    "#endif\n"
    "uniform sampler2D uSceneDepth;\n"
    "uniform vec4 uProjParams;\n"
    "uniform vec2 uSunUV;\n"
    "uniform vec2 uSceneTexel;\n"
    "uniform vec4 uOpts;\n"
    "varying vec2 vUV;\n"
    "float readD(vec2 uv) {\n"
    "    vec4 s = texture2D(uSceneDepth, clamp(uv, vec2(0.001), vec2(0.999)));\n"
    "    return (uOpts.x > 0.5) ? dot(s.rgb, vec3(1.0, 1.0/255.0, 1.0/65025.0)) : s.r;\n"
    "}\n"
    "void main() {\n"
    "    vec2 o = uSceneTexel * 0.5;\n"
    "    float sky = 0.0;\n"
    "    sky += smoothstep(0.99968, 0.99994, readD(vUV + vec2(-o.x, -o.y)));\n"
    "    sky += smoothstep(0.99968, 0.99994, readD(vUV + vec2( o.x, -o.y)));\n"
    "    sky += smoothstep(0.99968, 0.99994, readD(vUV + vec2(-o.x,  o.y)));\n"
    "    sky += smoothstep(0.99968, 0.99994, readD(vUV + vec2( o.x,  o.y)));\n"
    "    sky *= 0.25;\n"
    "    float asp = uProjParams.y / max(uProjParams.x, 0.01);\n"
    "    vec2 dd = vec2((vUV.x - uSunUV.x) * asp, vUV.y - uSunUV.y);\n"
    "    float d2 = dot(dd, dd);\n"
    "    float lobe = 0.06 + 0.94 * exp(-d2 * 3.6);\n"
    "    float sunCore = smoothstep(0.16, 0.0, sqrt(d2));\n"
    "    float occ = sky * clamp(lobe + sunCore * 0.35, 0.0, 1.0);\n"
    "    gl_FragColor = vec4(occ, 0.0, 0.0, 1.0);\n"
    "}\n";

static const char *FS_GR_RAD =
    "#ifdef GL_FRAGMENT_PRECISION_HIGH\n"
    "precision highp float;\n"
    "#else\n"
    "precision mediump float;\n"
    "#endif\n"
    "uniform sampler2D uTex;\n"
    "uniform vec2 uSunUV;\n"
    "uniform vec2 uRadStep;\n"
    "varying vec2 vUV;\n"
    "void main() {\n"
    "    vec2 rel = vUV - uSunUV;\n"
    "    float q = uRadStep.x;\n"
    "    float dec = uRadStep.y;\n"
    "    float curQ = 1.0;\n"
    "    float curW = 1.0;\n"
    "    float acc = 0.0;\n"
    "    float wSum = 0.0;\n"
    "    for (int i = 0; i < 8; i++) {\n"
    "        vec2 uv = clamp(uSunUV + rel * curQ, vec2(0.002), vec2(0.998));\n"
    "        acc += texture2D(uTex, uv).r * curW;\n"
    "        wSum += curW;\n"
    "        curQ *= q;\n"
    "        curW *= dec;\n"
    "    }\n"
    "    gl_FragColor = vec4(acc / max(wSum, 1e-4), 0.0, 0.0, 1.0);\n"
    "}\n";

#if REFL_MASK_ENABLED
static const char *FS_REFL_MASK =
    "#ifdef GL_FRAGMENT_PRECISION_HIGH\n"
    "precision highp float;\n"
    "#else\n"
    "precision mediump float;\n"
    "#endif\n"
    "uniform sampler2D uSceneDepth;\n"
    "uniform vec2 uProjZ;\n"
    "uniform vec4 uMaskOpts;\n"
    "uniform vec4 uMaskVal;\n"
    "float unpack24(vec4 c) {\n"
    "    return dot(c.rgb, vec3(1.0, 1.0/255.0, 1.0/65025.0));\n"
    "}\n"
    "float linZ(float d) {\n"
    "    float z_ndc = d * 2.0 - 1.0;\n"
    "    float z_view = -uProjZ.y / min(z_ndc + uProjZ.x, -1e-5);\n"
    "    return max(-z_view, 0.01);\n"
    "}\n"
    "void main() {\n"
    "    vec2 suv = clamp(gl_FragCoord.xy * uMaskOpts.yz, vec2(0.001), vec2(0.999));\n"
    "    vec4 s = texture2D(uSceneDepth, suv);\n"
    "    float sd = (uMaskOpts.x > 0.5) ? unpack24(s) : s.r;\n"
    "    if (sd < 0.99985) {\n"
    "        float zScene = linZ(sd);\n"
    "        float zFrag  = linZ(gl_FragCoord.z);\n"
    "        if (zFrag > zScene + max(0.40, zScene * 0.035)) discard;\n"
    "    }\n"
    "    gl_FragColor = uMaskVal;\n"
    "}\n";
#endif

static const char *FS_POST =
    "#ifdef GL_FRAGMENT_PRECISION_HIGH\n"
    "precision highp float;\n"
    "#else\n"
    "precision mediump float;\n"
    "#endif\n"
    "uniform sampler2D uSceneTex;\n"
    "uniform sampler2D uBloomTight;\n"
    "uniform sampler2D uBloomWide;\n"
    "uniform sampler2D uSceneDepth;\n"
    "uniform sampler2D uGodRays;\n"
    "uniform vec4 uFxOn;\n"
    "uniform vec4 uBloomParams;\n"
    "uniform vec4 uGrTint;\n"
    "uniform vec3 uSunDirView;\n"
    "uniform vec4 uSunMisc;\n"
    "uniform vec4 uProjParams;\n"
    "uniform vec2 uProjZ;\n"
    "uniform vec2 uSceneTexel;\n"
    "uniform vec2 uGrTexel;\n"
    "uniform sampler2D uReflMask;\n"
    "uniform sampler2D uShadowNear;\n"
    "uniform mat4 uToShadowNear;\n"
    "uniform vec4 uReflExtra;\n"
    "uniform vec4 uReflParams;\n"
    "uniform vec4 uReflFog;\n"
    "varying vec2 vUV;\n"
    "float readSceneD(vec2 uv) {\n"
    "    vec4 s = texture2D(uSceneDepth, clamp(uv, vec2(0.001), vec2(0.999)));\n"
    "    return (uSunMisc.z > 0.5) ? dot(s.rgb, vec3(1.0, 1.0/255.0, 1.0/65025.0)) : s.r;\n"
    "}\n"
    "vec3 reconViewPos(vec2 uv, float d) {\n"
    "    float z_ndc = d * 2.0 - 1.0;\n"
    "    float z_view = -uProjZ.y / min(z_ndc + uProjZ.x, -1e-5);\n"
    "    float z_dist = max(-z_view, 0.01);\n"
    "    vec2 ndc = uv * 2.0 - 1.0;\n"
    "    vec3 ray = vec3((ndc.x + uProjParams.z) / uProjParams.x,\n"
    "                    (ndc.y + uProjParams.w) / uProjParams.y, -1.0);\n"
    "    return ray * z_dist;\n"
    "}\n"
    "vec2 projViewToUV(vec3 pv) {\n"
    "    float w = max(-pv.z, 0.05);\n"
    "    vec2 ndc = vec2((uProjParams.x * pv.x + uProjParams.z * pv.z) / w,\n"
    "                    (uProjParams.y * pv.y + uProjParams.w * pv.z) / w);\n"
    "    return ndc * 0.5 + 0.5;\n"
    "}\n"
    "void main() {\n"
    "    vec3 col = texture2D(uSceneTex, vUV).rgb;\n"
    "    bool hasD = (uSunMisc.z > -0.5);\n"
    "    float d = hasD ? readSceneD(vUV) : 1.0;\n"
    "    float skyMask = hasD ? smoothstep(0.99978, 0.99995, d) : 0.0;\n"
    "    vec2 ndc = vUV * 2.0 - 1.0;\n"
    "    vec3 viewRay = normalize(vec3((ndc.x + uProjParams.z) / max(uProjParams.x, 0.01),\n"
    "                                  (ndc.y + uProjParams.w) / max(uProjParams.y, 0.01), -1.0));\n"
    "    float cosT = max(dot(viewRay, uSunDirView), 0.0);\n"
    "    if (uFxOn.w > 0.5 && hasD && d < 0.99985) {\n"
    "        vec4 rm = (uReflExtra.x > 0.5) ? texture2D(uReflMask, vUV) : vec4(1.0, uReflParams.z, 1.0, 1.0);\n"
    "        if (rm.r >= 0.02) {\n"
    "            vec3 pV = reconViewPos(vUV, d);\n"
    "            float dist = length(pV);\n"
    "            if (dist < uReflFog.w) {\n"
    "                float dL = readSceneD(vUV - vec2(uSceneTexel.x, 0.0));\n"
    "                float dR = readSceneD(vUV + vec2(uSceneTexel.x, 0.0));\n"
    "                float dD = readSceneD(vUV - vec2(0.0, uSceneTexel.y));\n"
    "                float dU = readSceneD(vUV + vec2(0.0, uSceneTexel.y));\n"
    "                vec3 pL = reconViewPos(vUV - vec2(uSceneTexel.x, 0.0), dL);\n"
    "                vec3 pR = reconViewPos(vUV + vec2(uSceneTexel.x, 0.0), dR);\n"
    "                vec3 pD = reconViewPos(vUV - vec2(0.0, uSceneTexel.y), dD);\n"
    "                vec3 pU = reconViewPos(vUV + vec2(0.0, uSceneTexel.y), dU);\n"
    "                vec3 dx = (abs(pR.z - pV.z) < abs(pV.z - pL.z)) ? (pR - pV) : (pV - pL);\n"
    "                vec3 dy = (abs(pU.z - pV.z) < abs(pV.z - pD.z)) ? (pU - pV) : (pV - pD);\n"
    "                float maxJump = max(max(length(dx), length(dy)), 0.001);\n"
    "                vec3 nRaw = cross(dx, dy);\n"
    "                float nLen = length(nRaw);\n"
    "                vec3 nV = (nLen > 1e-6) ? (nRaw / nLen) : vec3(0.0, 0.0, 1.0);\n"
    "                vec3 V = -viewRay;\n"
    "                float NdotV = max(dot(nV, V), 0.0);\n"
    "                float edgeSmooth = 1.0 - smoothstep(0.25, 0.90, maxJump / max(dist * 0.03, 0.12));\n"
    "                float lum = dot(col, vec3(0.2126, 0.7152, 0.0722));\n"
    "                float matMask;\n"
    "                float surfGloss;\n"
    "                float ssrW;\n"
    "                float specTint;\n"
    "                if (uReflExtra.x > 0.5) {\n"
    "                    matMask = rm.r;\n"
    "                    surfGloss = clamp(mix(uReflParams.z, rm.g, 0.75), 0.15, 0.98);\n"
    "                    ssrW = rm.b;\n"
    "                    specTint = 1.0;\n"
    "                } else {\n"
    "                    float greenDom = col.g - max(col.r, col.b);\n"
    "                    float vegMask = smoothstep(0.005, 0.075, greenDom);\n"
    "                    float sat = max(col.r, max(col.g, col.b)) - min(col.r, min(col.g, col.b));\n"
    "                    float neutralMask = 1.0 - smoothstep(0.10, 0.35, sat);\n"
    "                    float glassHint = smoothstep(0.28, 0.06, lum) * neutralMask * smoothstep(0.015, 0.04, lum + 0.02);\n"
    "                    matMask = (1.0 - vegMask * 0.92) * clamp(0.50 + 0.45 * neutralMask + 0.50 * glassHint, 0.0, 1.35);\n"
    "                    surfGloss = clamp(uReflParams.z, 0.0, 1.0);\n"
    "                    ssrW = 1.0;\n"
    "                    specTint = 0.35 + 0.65 * neutralMask;\n"
    "                }\n"
    "                float shSpec = 1.0;\n"
    "                if (uReflExtra.y > 0.5) {\n"
    "                    vec4 scN4 = uToShadowNear * vec4(pV + nV * 0.12, 1.0);\n"
    "                    vec3 scN = (scN4.xyz / max(scN4.w, 1e-5)) * 0.5 + 0.5;\n"
    "                    if (scN.x > 0.004 && scN.x < 0.996 && scN.y > 0.004 && scN.y < 0.996 &&\n"
    "                        scN.z > 0.001 && scN.z < 0.999) {\n"
    "                        vec4 sdS = texture2D(uShadowNear, scN.xy);\n"
    "                        float shD = (uReflExtra.z > 0.5) ? dot(sdS.rgb, vec3(1.0, 1.0/255.0, 1.0/65025.0)) : sdS.r;\n"
    "                        shSpec = (shD >= scN.z - 0.0025) ? 1.0 : 0.12;\n"
    "                    }\n"
    "                }\n"
    "                float whiteSafe = 1.0 - smoothstep(0.84, 1.0, lum) * 0.55;\n"
    "                float rFade = (1.0 - smoothstep(uReflFog.w * 0.55, uReflFog.w, dist)) * edgeSmooth;\n"
    "                float fres = mix(0.04, 1.0, pow(max(1.0 - NdotV, 1e-4), 4.0));\n"
    "                vec3 R = reflect(-V, nV);\n"
    "                vec3 horizon = uReflFog.rgb * 1.12;\n"
    "                vec3 zenith = mix(uReflFog.rgb, vec3(0.26, 0.50, 0.88), 0.72);\n"
    "                vec3 gndBounce = vec3(0.14, 0.16, 0.13);\n"
    "                vec3 skyCol = (R.y >= 0.0) ? mix(horizon, zenith, clamp(R.y * 1.25, 0.0, 1.0))\n"
    "                                           : mix(horizon * 0.70, gndBounce, clamp(-R.y * 2.2, 0.0, 1.0));\n"
    "                float rSun = pow(max(dot(R, uSunDirView), 1e-4), 10.0) * mix(0.20, 1.0, shSpec);\n"
    "                vec3 reflCol = skyCol + uGrTint.rgb * (rSun * 0.42);\n"
    "                if (uReflParams.w > 0.5 && matMask > 0.20 && ssrW > 0.10 && fres > 0.08 && dist < 140.0 && R.z < 0.65) {\n"
    "                    float ssrHit = 0.0;\n"
    "                    float prevT = 0.0;\n"
    "                    float hitT = 0.0;\n"
    "                    float stepT = max(0.45, dist * 0.025);\n"
    "                    for (int i = 0; i < 10; i++) {\n"
    "                        vec3 rp = pV + R * stepT;\n"
    "                        if (ssrHit < 0.5 && rp.z < -0.25) {\n"
    "                            vec2 ruv = projViewToUV(rp);\n"
    "                            if (ruv.x > 0.01 && ruv.x < 0.99 && ruv.y > 0.01 && ruv.y < 0.99) {\n"
    "                                float rd = readSceneD(ruv);\n"
    "                                if (rd < 0.9995) {\n"
    "                                    float hitZ = reconViewPos(ruv, rd).z;\n"
    "                                    float dz = rp.z - hitZ;\n"
    "                                    float thk = max(0.40, stepT * 0.30);\n"
    "                                    if (stepT > max(0.40, dist * 0.015) && dz < 0.0 && dz > -thk) {\n"
    "                                        ssrHit = 1.0;\n"
    "                                        hitT = stepT;\n"
    "                                    }\n"
    "                                }\n"
    "                            }\n"
    "                        }\n"
    "                        if (ssrHit < 0.5) prevT = stepT;\n"
    "                        stepT *= 1.48;\n"
    "                    }\n"
    "                    if (ssrHit > 0.5) {\n"
    "                        float loT = prevT;\n"
    "                        float hiT = hitT;\n"
    "                        vec2 ssrUV = projViewToUV(pV + R * hiT);\n"
    "                        for (int j = 0; j < 2; j++) {\n"
    "                            float midT = 0.5 * (loT + hiT);\n"
    "                            vec3 mp = pV + R * midT;\n"
    "                            vec2 muv = projViewToUV(mp);\n"
    "                            float md = readSceneD(muv);\n"
    "                            if (muv.x > 0.01 && muv.x < 0.99 && muv.y > 0.01 && muv.y < 0.99 &&\n"
    "                                md < 0.9995 && mp.z < reconViewPos(muv, md).z) {\n"
    "                                hiT = midT;\n"
    "                                ssrUV = muv;\n"
    "                            } else {\n"
    "                                loT = midT;\n"
    "                            }\n"
    "                        }\n"
    "                        float sEdge = min(min(ssrUV.x, 1.0 - ssrUV.x), min(ssrUV.y, 1.0 - ssrUV.y));\n"
    "                        float sFade = smoothstep(0.01, 0.12, sEdge) * (1.0 - smoothstep(0.35, 0.65, R.z));\n"
    "                        reflCol = mix(reflCol, texture2D(uSceneTex, ssrUV).rgb, sFade * ssrW * 0.82);\n"
    "                    }\n"
    "                }\n"
    "                float rMix = clamp(fres * uReflParams.x * matMask * whiteSafe * rFade, 0.0, 0.62);\n"
    "                col = mix(col, reflCol, rMix);\n"
    "                vec3 hSum = uSunDirView + V;\n"
    "                float hLen = length(hSum);\n"
    "                vec3 H = (hLen > 1e-5) ? (hSum / hLen) : V;\n"
    "                float specPow = mix(24.0, 180.0, surfGloss);\n"
    "                float ndotl = smoothstep(-0.02, 0.25, dot(nV, uSunDirView));\n"
    "                float spec = pow(max(dot(nV, H), 1e-4), specPow) * ndotl * shSpec;\n"
    "                col += uGrTint.rgb * (spec * uReflParams.y * matMask * specTint * rFade);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (uFxOn.z > 0.5 && hasD && uSunMisc.y > 0.001) {\n"
    "        float sunDisc = smoothstep(0.9988, 0.99975, cosT);\n"
    "        float innerGlow = pow(max(cosT, 1e-4), 200.0) * 0.72;\n"
    "        float corona = pow(max(cosT, 1e-4), 38.0) * 0.48;\n"
    "        float mie = pow(max(cosT, 1e-4), 6.0) * 0.28;\n"
    "        col += uGrTint.rgb * ((sunDisc * 1.05 + innerGlow + corona) * skyMask + mie * mix(0.32, 1.0, skyMask)) * uSunMisc.x * uSunMisc.y;\n"
    "    }\n"
    "    if (uFxOn.y > 0.5 && hasD) {\n"
    "        vec2 go = uGrTexel * 0.95;\n"
    "        vec2 gr2 = texture2D(uGodRays, vUV + vec2( go.x,  go.y)).rg;\n"
    "        gr2 += texture2D(uGodRays, vUV + vec2(-go.x,  go.y)).rg;\n"
    "        gr2 += texture2D(uGodRays, vUV + vec2( go.x, -go.y)).rg;\n"
    "        gr2 += texture2D(uGodRays, vUV + vec2(-go.x, -go.y)).rg;\n"
    "        gr2 *= 0.25;\n"
    "        float grSum = gr2.r * uGrTint.a * mix(1.0, 0.42, skyMask)\n"
    "                    + gr2.g * uReflExtra.w * mix(1.0, 0.36, skyMask);\n"
    "        col += uGrTint.rgb * grSum;\n"
    "    }\n"
    "    if (uFxOn.x > 0.5) {\n"
    "        vec3 bTight = texture2D(uBloomTight, vUV).rgb;\n"
    "        vec3 bWide  = texture2D(uBloomWide, vUV).rgb;\n"
    "        col += (bTight * uBloomParams.y + bWide * uBloomParams.z) * uBloomParams.x;\n"
    "    }\n"
    "    if (uBloomParams.w > 0.5) {\n"
    "        col *= uSunMisc.w;\n"
    "        float m = max(col.r, max(col.g, col.b));\n"
    "        if (m > 0.85) {\n"
    "            float ex = m - 0.85;\n"
    "            float nm = 0.85 + (0.15 * ex) / (ex + 0.15);\n"
    "            col *= (nm / max(m, 1e-4));\n"
    "            col = mix(col, vec3(nm), smoothstep(1.05, 2.20, m) * 0.45);\n"
    "        }\n"
    "    }\n"
    "    gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);\n"
    "}\n";

/* ---------- Internal GL resources ---------- */

struct DepthRT {
    GLuint fbo;
    GLuint tex;
    GLuint rbo_depth;
    int    w, h;
    int    fmt;
};

struct DepthProgs {
    GLuint solid;
    GLint  s_mvp;
    GLuint alpha;
    GLint  a_mvp;
    GLint  a_tex;
    GLint  a_cut;
};

static int g_gl_inited = 0;
static int g_has_depth_tex_ext = 0;
static int g_max_tex_size = 2048;

static struct DepthProgs g_dp_hw;
static struct DepthProgs g_dp_rgb;

static GLuint g_prog_comp = 0;
static GLint  g_loc_c_scene_d = -1;
static GLint  g_loc_c_sh_near = -1;
static GLint  g_loc_c_sh_far = -1;
static GLint  g_loc_c_to_near = -1;
static GLint  g_loc_c_to_far = -1;
static GLint  g_loc_c_proj = -1;
static GLint  g_loc_c_projz = -1;
static GLuint g_prog_fog = 0;
static GLint  g_loc_f_scene_d = -1;
static GLint  g_loc_f_projz = -1;
static GLint  g_loc_f_range = -1;
static GLint  g_loc_f_color = -1;
static GLint  g_loc_c_sun = -1;
static GLint  g_loc_c_sctex = -1;
static GLint  g_loc_c_shtex = -1;
static GLint  g_loc_c_shpar = -1;
static GLint  g_loc_c_shopts = -1;
static GLint  g_loc_c_shex = -1;
static GLint  g_loc_c_ssao = -1;

static GLuint g_quad_vbo = 0;
static struct DepthRT g_rt_scene;
static struct DepthRT g_rt_sh_near;
static struct DepthRT g_rt_sh_far;

struct ReflMaskRT {
    GLuint fbo;
    GLuint tex;
    GLuint rbo_depth;
    int    w, h;
};
static struct ReflMaskRT g_rt_refl_mask;
static int g_refl_mask_draws = 0;
#if REFL_MASK_ENABLED
static GLuint g_prog_rmask = 0;
static GLint  g_loc_rm_mvp = -1;
static GLint  g_loc_rm_depth = -1;
static GLint  g_loc_rm_projz = -1;
static GLint  g_loc_rm_opts = -1;
static GLint  g_loc_rm_val = -1;
#endif

static const char *fmt_name(int fmt) {
    switch (fmt) {
        case DFMT_DEPTH32: return "depth32";
        case DFMT_DEPTH16: return "depth16";
        case DFMT_RGB24:   return "rgb24";
        default:           return "none";
    }
}

static GLuint compile_internal_shader(GLenum type, const char *src, const char *label) {
    GLuint sh = glCreateShader(type);
    if (!sh) return 0;
    const GLchar *arr[1] = { src };
    if (g_sys_ShaderSource) g_sys_ShaderSource(sh, 1, arr, NULL);
    else glShaderSource(sh, 1, arr, NULL);
    if (g_sys_CompileShader) g_sys_CompileShader(sh);
    else glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char logbuf[512];
        GLsizei len = 0;
        glGetShaderInfoLog(sh, sizeof(logbuf), &len, logbuf);
        char msg[600];
        snprintf(msg, sizeof(msg), "sh-err %s: %s", label, logbuf);
        glog(msg);
        glDeleteShader(sh);
        return 0;
    }
    return sh;
}

static GLuint link_internal_prog(const char *vs_src, const char *fs_src,
                                 const char *a0, const char *a1, const char *label) {
    GLuint vs = compile_internal_shader(GL_VERTEX_SHADER, vs_src, label);
    GLuint fs = compile_internal_shader(GL_FRAGMENT_SHADER, fs_src, label);
    if (!vs || !fs) {
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
        return 0;
    }
    GLuint p = glCreateProgram();
    glAttachShader(p, vs);
    glAttachShader(p, fs);
    if (a0) glBindAttribLocation(p, 0, a0);
    if (a1) glBindAttribLocation(p, 1, a1);
    glLinkProgram(p);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char logbuf[512];
        GLsizei len = 0;
        glGetProgramInfoLog(p, sizeof(logbuf), &len, logbuf);
        char msg[600];
        snprintf(msg, sizeof(msg), "link-err %s: %s", label, logbuf);
        glog(msg);
        glDeleteProgram(p);
        return 0;
    }
    return p;
}

static void destroy_depth_rt(struct DepthRT *rt) {
    if (rt->fbo) { glDeleteFramebuffers(1, &rt->fbo); rt->fbo = 0; }
    if (rt->tex) { glDeleteTextures(1, &rt->tex); rt->tex = 0; }
    if (rt->rbo_depth) { glDeleteRenderbuffers(1, &rt->rbo_depth); rt->rbo_depth = 0; }
    rt->w = 0; rt->h = 0; rt->fmt = DFMT_NONE;
}

static int try_build_depth_rt(struct DepthRT *rt, int w, int h, int try_fmt) {
    destroy_depth_rt(rt);
    glGenFramebuffers(1, &rt->fbo);
    glGenTextures(1, &rt->tex);
    glBindFramebuffer(GL_FRAMEBUFFER, rt->fbo);
    glBindTexture(GL_TEXTURE_2D, rt->tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    if (try_fmt == DFMT_DEPTH32 || try_fmt == DFMT_DEPTH16) {
        GLenum dtype = (try_fmt == DFMT_DEPTH32) ? GL_UNSIGNED_INT : GL_UNSIGNED_SHORT;
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT, w, h, 0,
                     GL_DEPTH_COMPONENT, dtype, NULL);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, rt->tex, 0);
    } else {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, rt->tex, 0);
        glGenRenderbuffers(1, &rt->rbo_depth);
        glBindRenderbuffer(GL_RENDERBUFFER, rt->rbo_depth);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, w, h);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rt->rbo_depth);
    }

    GLenum st = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (st != GL_FRAMEBUFFER_COMPLETE) {
        destroy_depth_rt(rt);
        return 0;
    }
    rt->w = w; rt->h = h; rt->fmt = try_fmt;
    return 1;
}

static int ensure_depth_rt(struct DepthRT *rt, int w, int h, int force_fmt) {
    if (w < 64) w = 64;
    if (h < 64) h = 64;
    if (w > g_max_tex_size) w = g_max_tex_size;
    if (h > g_max_tex_size) h = g_max_tex_size;
    if (rt->fbo && rt->w == w && rt->h == h && rt->fmt != DFMT_NONE &&
        (force_fmt == DFMT_NONE || rt->fmt == force_fmt)) return 1;

    if (force_fmt != DFMT_NONE) {
        return try_build_depth_rt(rt, w, h, force_fmt);
    }
    int ok = 0;
    if (g_has_depth_tex_ext && !g_sh_force_rgba) {
        ok = try_build_depth_rt(rt, w, h, DFMT_DEPTH32);
        if (!ok) ok = try_build_depth_rt(rt, w, h, DFMT_DEPTH16);
    }
    if (!ok) ok = try_build_depth_rt(rt, w, h, DFMT_RGB24);
    return ok;
}

static int ensure_depth_progs(struct DepthProgs *dp, int rgb24) {
    if (dp->solid && dp->alpha) return 1;
    if (!dp->solid) {
        dp->solid = link_internal_prog(
            VS_DEPTH_SOLID, rgb24 ? FS_DEPTH_RGB24 : FS_DEPTH_HW,
            "aPos", NULL, rgb24 ? "ds_rgb" : "ds_hw");
        if (dp->solid) dp->s_mvp = glGetUniformLocation(dp->solid, "uMVP");
    }
    if (!dp->alpha) {
        dp->alpha = link_internal_prog(
            VS_DEPTH_ALPHA, rgb24 ? FS_DEPTH_ALPHA_RGB24 : FS_DEPTH_ALPHA_HW,
            "aPos", "aUV", rgb24 ? "da_rgb" : "da_hw");
        if (dp->alpha) {
            dp->a_mvp = glGetUniformLocation(dp->alpha, "uMVP");
            dp->a_tex = glGetUniformLocation(dp->alpha, "uTex");
            dp->a_cut = glGetUniformLocation(dp->alpha, "uAlphaCut");
        }
    }
    return dp->solid && dp->alpha;
}

static int ensure_internal_base(void) {
    if (!g_gl_inited) {
        init_sys_gl();
        g_gl_inited = 1;
        const char *ext = (const char *)glGetString(GL_EXTENSIONS);
        if (ext && strstr(ext, "GL_OES_depth_texture")) g_has_depth_tex_ext = 1;
        GLint mt = 2048;
        glGetIntegerv(GL_MAX_TEXTURE_SIZE, &mt);
        if (mt >= 512) g_max_tex_size = mt;

        static const GLfloat quad[8] = { -1.0f, -1.0f,  1.0f, -1.0f,  -1.0f, 1.0f,  1.0f, 1.0f };
        glGenBuffers(1, &g_quad_vbo);
        glBindBuffer(GL_ARRAY_BUFFER, g_quad_vbo);
        glBufferData(GL_ARRAY_BUFFER, sizeof(quad), quad, GL_STATIC_DRAW);

        g_prog_fog = link_internal_prog(VS_COMP, FS_FOG, "aPos", NULL, "fog");
        if (g_prog_fog) {
            g_loc_f_scene_d = glGetUniformLocation(g_prog_fog, "uSceneDepth");
            g_loc_f_projz   = glGetUniformLocation(g_prog_fog, "uProjZ");
            g_loc_f_range   = glGetUniformLocation(g_prog_fog, "uFogRange");
            g_loc_f_color   = glGetUniformLocation(g_prog_fog, "uFogColor");
        }

        g_prog_comp = link_internal_prog(VS_COMP, FS_COMP, "aPos", NULL, "comp");
        if (g_prog_comp) {
            g_loc_c_scene_d = glGetUniformLocation(g_prog_comp, "uSceneDepth");
            g_loc_c_sh_near = glGetUniformLocation(g_prog_comp, "uShadowNear");
            g_loc_c_sh_far  = glGetUniformLocation(g_prog_comp, "uShadowFar");
            g_loc_c_to_near = glGetUniformLocation(g_prog_comp, "uToShadowNear");
            g_loc_c_to_far  = glGetUniformLocation(g_prog_comp, "uToShadowFar");
            g_loc_c_proj    = glGetUniformLocation(g_prog_comp, "uProjParams");
            g_loc_c_projz   = glGetUniformLocation(g_prog_comp, "uProjZ");
            g_loc_c_sun     = glGetUniformLocation(g_prog_comp, "uSunDirView");
            g_loc_c_sctex   = glGetUniformLocation(g_prog_comp, "uSceneTexel");
            g_loc_c_shtex   = glGetUniformLocation(g_prog_comp, "uShTexel");
            g_loc_c_shpar   = glGetUniformLocation(g_prog_comp, "uShParams");
            g_loc_c_shopts  = glGetUniformLocation(g_prog_comp, "uShOpts");
            g_loc_c_shex    = glGetUniformLocation(g_prog_comp, "uShExtras");
            g_loc_c_ssao    = glGetUniformLocation(g_prog_comp, "uSsao");
        }
    }
    return g_prog_comp != 0;
}

/* ---------- GL State Save / Restore ---------- */

struct SavedAttr {
    GLint enabled, vbo, size, type, norm, stride;
    void *ptr;
};

static int ensure_blit3d_prog(void) {
    if (g_prog_blit3d) return 1;
    init_sys_gl();
    static const char *vs_src =
        "attribute vec2 aPos;\n"
        "varying vec2 vUv;\n"
        "void main(){ vUv=aPos*0.5+0.5; gl_Position=vec4(aPos,0.0,1.0); }\n";
    static const char *fs_src =
        "precision mediump float;\n"
        "varying vec2 vUv;\n"
        "uniform sampler2D uTex;\n"
        "void main(){ gl_FragColor=texture2D(uTex,vUv); }\n";
    GLuint pg = link_internal_prog(vs_src, fs_src, "aPos", NULL, "blit3d");
    if (!pg) return 0;
    g_prog_blit3d = pg;
    g_loc_b3d_tex = glGetUniformLocation(pg, "uTex");
    return 1;
}

static int ensure_3d_rt(int w, int h) {
    if (g_rt_3d.fbo && g_rt_3d.w == w && g_rt_3d.h == h) return 1;
    g_in_pass = 1;
    GLint pfbo = 0, ptex = 0, prbo = 0;
    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &pfbo);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &ptex);
    glGetIntegerv(GL_RENDERBUFFER_BINDING, &prbo);
    if (g_rt_3d.fbo) { glDeleteFramebuffers(1, &g_rt_3d.fbo); g_rt_3d.fbo = 0; }
    if (g_rt_3d.tex) { glDeleteTextures(1, &g_rt_3d.tex); g_rt_3d.tex = 0; }
    if (g_rt_3d.rbo) { glDeleteRenderbuffers(1, &g_rt_3d.rbo); g_rt_3d.rbo = 0; }
    glGenTextures(1, &g_rt_3d.tex);
    glBindTexture(GL_TEXTURE_2D, g_rt_3d.tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glGenRenderbuffers(1, &g_rt_3d.rbo);
    glBindRenderbuffer(GL_RENDERBUFFER, g_rt_3d.rbo);
    const char *exts3d = (const char *)glGetString(GL_EXTENSIONS);
    int tried24 = 0;
    if (exts3d && strstr(exts3d, "GL_OES_depth24")) {
        glRenderbufferStorage(GL_RENDERBUFFER, 0x81A6, w, h);
        tried24 = 1;
    } else {
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, w, h);
    }
    glGenFramebuffers(1, &g_rt_3d.fbo);
    C_ORIG(BindFramebuffer, GL_FRAMEBUFFER, g_rt_3d.fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, g_rt_3d.tex, 0);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, g_rt_3d.rbo);
    GLenum st = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (st != GL_FRAMEBUFFER_COMPLETE && tried24) {
        glBindRenderbuffer(GL_RENDERBUFFER, g_rt_3d.rbo);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, w, h);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, g_rt_3d.rbo);
        st = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    }
    C_ORIG(BindFramebuffer, GL_FRAMEBUFFER, (GLuint)pfbo);
    glBindTexture(GL_TEXTURE_2D, (GLuint)ptex);
    glBindRenderbuffer(GL_RENDERBUFFER, (GLuint)prbo);
    g_in_pass = 0;
    if (st != GL_FRAMEBUFFER_COMPLETE) {
        char em[96]; snprintf(em, sizeof(em), "v3-r3d fbo_fail %dx%d st=0x%x", w, h, (unsigned)st); glog(em);
        if (g_rt_3d.fbo) { glDeleteFramebuffers(1, &g_rt_3d.fbo); g_rt_3d.fbo = 0; }
        if (g_rt_3d.tex) { glDeleteTextures(1, &g_rt_3d.tex); g_rt_3d.tex = 0; }
        if (g_rt_3d.rbo) { glDeleteRenderbuffers(1, &g_rt_3d.rbo); g_rt_3d.rbo = 0; }
        g_rt_3d.w = g_rt_3d.h = 0;
        return 0;
    }
    g_rt_3d.w = w; g_rt_3d.h = h;
    char om[96]; snprintf(om, sizeof(om), "v3-r3d alloc %dx%d pct=%d", w, h, g_res_scale); glog(om);
    return 1;
}

struct PostRT { GLuint fbo, tex; int w, h; };
static struct PostRT g_rt_b0 = {0, 0, 0, 0};
static struct PostRT g_rt_b1 = {0, 0, 0, 0};
static struct PostRT g_rt_b2 = {0, 0, 0, 0};
static struct PostRT g_rt_gr = {0, 0, 0, 0};
static struct PostRT g_rt_gr2 = {0, 0, 0, 0};

static GLuint g_prog_bext = 0, g_prog_blur = 0, g_prog_gr = 0, g_prog_post = 0;
static GLint  g_loc_be_tex = -1, g_loc_be_texel = -1, g_loc_be_par = -1;
static GLint  g_loc_bl_tex = -1, g_loc_bl_off = -1;
static GLint  g_loc_gr_depth = -1, g_loc_gr_sh_near = -1, g_loc_gr_sh_far = -1;
static GLint  g_loc_gr_to_near = -1, g_loc_gr_to_far = -1;
static GLint  g_loc_gr_proj = -1, g_loc_gr_projz = -1, g_loc_gr_sun = -1;
static GLint  g_loc_gr_opts = -1, g_loc_gr_par = -1;
static GLuint g_prog_gr_occ = 0, g_prog_gr_rad = 0;
static GLint  g_loc_go_depth = -1, g_loc_go_proj = -1, g_loc_go_sunuv = -1, g_loc_go_texel = -1, g_loc_go_opts = -1;
static GLint  g_loc_grr_tex = -1, g_loc_grr_sunuv = -1, g_loc_grr_step = -1;
static float pow8f_fast(float x) { x = x * x; x = x * x; x = x * x; return x; }
static GLint  g_loc_p_sc = -1, g_loc_p_bt = -1, g_loc_p_bw = -1, g_loc_p_sd = -1, g_loc_p_gr = -1;
static GLint  g_loc_p_fx = -1, g_loc_p_bpar = -1, g_loc_p_grt = -1, g_loc_p_sund = -1, g_loc_p_sunm = -1;
static GLint  g_loc_p_proj = -1, g_loc_p_projz = -1, g_loc_p_sctex = -1, g_loc_p_grtex = -1;
static GLint  g_loc_p_rpar = -1, g_loc_p_rfog = -1;
static GLint  g_loc_p_rmask = -1, g_loc_p_shn = -1, g_loc_p_ton = -1, g_loc_p_rextra = -1;

static uint32_t g_post_frame = 0;
static struct FrustumP g_post_frustum;
static float g_post_sun_v[3] = { 0.45f, 0.78f, 0.42f };
static float g_post_sun_raw_z = 0.65f;
static int   g_post_sc_rgb = 1;
static float g_post_to_near[16];
static float g_post_to_far[16];
static int   g_post_use_far = 0;
static int   g_post_sh_rgb = 1;
static int   g_post_has_sh = 0;
static int   g_post_has_mask = 0;

static inline int need_post_fx(void) {
    return g_cfg_enabled && (g_bloom_on || g_godrays_on || g_sun_on || g_refl_on);
}

static inline int need_post_depth(void) {
    return g_cfg_enabled && (g_godrays_on || g_sun_on || g_refl_on);
}

static inline float post_smoothstep(float e0, float e1, float x) {
    float t = gf_clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

static void compute_sun_screen(const struct FrustumP *p, const float sun_v[3],
                               float out_uv[2], float *out_fwd, float *out_vis) {
    float fwd = -sun_v[2];
    float w_safe = (gf_abs(fwd) < 0.12f) ? 0.12f : gf_abs(fwd);
    float cx_clip = p->fx * sun_v[0] + p->cx * sun_v[2];
    float cy_clip = p->fy * sun_v[1] + p->cy * sun_v[2];
    out_uv[0] = (cx_clip / w_safe) * 0.5f + 0.5f;
    out_uv[1] = (cy_clip / w_safe) * 0.5f + 0.5f;
    *out_fwd = fwd;
    float s_fwd = post_smoothstep(0.02f, 0.25f, fwd);
    float edge = gf_max(gf_abs(out_uv[0] - 0.5f), gf_abs(out_uv[1] - 0.5f));
    float s_off = 1.0f - post_smoothstep(0.70f, 2.35f, edge);
    *out_vis = s_fwd * s_off;
}

static int ensure_post_rt(struct PostRT *rt, int w, int h) {
    if (w < 16) w = 16;
    if (h < 16) h = 16;
    if (w > g_max_tex_size) w = g_max_tex_size;
    if (h > g_max_tex_size) h = g_max_tex_size;
    if (rt->fbo && rt->w == w && rt->h == h) return 1;
    if (rt->fbo) { glDeleteFramebuffers(1, &rt->fbo); rt->fbo = 0; }
    if (rt->tex) { glDeleteTextures(1, &rt->tex); rt->tex = 0; }
    glGenTextures(1, &rt->tex);
    glBindTexture(GL_TEXTURE_2D, rt->tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glGenFramebuffers(1, &rt->fbo);
    C_ORIG(BindFramebuffer, GL_FRAMEBUFFER, rt->fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, rt->tex, 0);
    GLenum st = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (st != GL_FRAMEBUFFER_COMPLETE) {
        if (rt->fbo) { glDeleteFramebuffers(1, &rt->fbo); rt->fbo = 0; }
        if (rt->tex) { glDeleteTextures(1, &rt->tex); rt->tex = 0; }
        rt->w = rt->h = 0;
        return 0;
    }
    rt->w = w; rt->h = h;
    return 1;
}

static int ensure_post_progs(void) {
    (void)ensure_internal_base();
    if (!g_quad_vbo) return 0;
    if (!g_prog_bext) {
        g_prog_bext = link_internal_prog(VS_COMP, FS_BLOOM_EXT, "aPos", NULL, "bloom_ext");
        if (g_prog_bext) {
            g_loc_be_tex   = glGetUniformLocation(g_prog_bext, "uTex");
            g_loc_be_texel = glGetUniformLocation(g_prog_bext, "uTexel");
            g_loc_be_par   = glGetUniformLocation(g_prog_bext, "uParams");
        }
    }
    if (!g_prog_blur) {
        g_prog_blur = link_internal_prog(VS_COMP, FS_BLUR_KAWASE, "aPos", NULL, "bloom_blur");
        if (g_prog_blur) {
            g_loc_bl_tex = glGetUniformLocation(g_prog_blur, "uTex");
            g_loc_bl_off = glGetUniformLocation(g_prog_blur, "uOffset");
        }
    }
    if (!g_prog_gr) {
        g_prog_gr = link_internal_prog(VS_COMP, FS_GODRAYS, "aPos", NULL, "godrays");
        if (g_prog_gr) {
            g_loc_gr_depth   = glGetUniformLocation(g_prog_gr, "uSceneDepth");
            g_loc_gr_sh_near = glGetUniformLocation(g_prog_gr, "uShadowNear");
            g_loc_gr_sh_far  = glGetUniformLocation(g_prog_gr, "uShadowFar");
            g_loc_gr_to_near = glGetUniformLocation(g_prog_gr, "uToShadowNear");
            g_loc_gr_to_far  = glGetUniformLocation(g_prog_gr, "uToShadowFar");
            g_loc_gr_proj    = glGetUniformLocation(g_prog_gr, "uProjParams");
            g_loc_gr_projz   = glGetUniformLocation(g_prog_gr, "uProjZ");
            g_loc_gr_sun     = glGetUniformLocation(g_prog_gr, "uSunDirView");
            g_loc_gr_opts    = glGetUniformLocation(g_prog_gr, "uShOpts");
            g_loc_gr_par     = glGetUniformLocation(g_prog_gr, "uGrParams");
        }
    }
    if (!g_prog_gr_occ) {
        g_prog_gr_occ = link_internal_prog(VS_COMP, FS_GR_OCC, "aPos", NULL, "gr_occ");
        if (g_prog_gr_occ) {
            g_loc_go_depth = glGetUniformLocation(g_prog_gr_occ, "uSceneDepth");
            g_loc_go_proj  = glGetUniformLocation(g_prog_gr_occ, "uProjParams");
            g_loc_go_sunuv = glGetUniformLocation(g_prog_gr_occ, "uSunUV");
            g_loc_go_texel = glGetUniformLocation(g_prog_gr_occ, "uSceneTexel");
            g_loc_go_opts  = glGetUniformLocation(g_prog_gr_occ, "uOpts");
        }
    }
    if (!g_prog_gr_rad) {
        g_prog_gr_rad = link_internal_prog(VS_COMP, FS_GR_RAD, "aPos", NULL, "gr_rad");
        if (g_prog_gr_rad) {
            g_loc_grr_tex   = glGetUniformLocation(g_prog_gr_rad, "uTex");
            g_loc_grr_sunuv = glGetUniformLocation(g_prog_gr_rad, "uSunUV");
            g_loc_grr_step  = glGetUniformLocation(g_prog_gr_rad, "uRadStep");
        }
    }
    if (!g_prog_post) {
        g_prog_post = link_internal_prog(VS_COMP, FS_POST, "aPos", NULL, "post_fx");
        if (g_prog_post) {
            g_loc_p_sc    = glGetUniformLocation(g_prog_post, "uSceneTex");
            g_loc_p_bt    = glGetUniformLocation(g_prog_post, "uBloomTight");
            g_loc_p_bw    = glGetUniformLocation(g_prog_post, "uBloomWide");
            g_loc_p_sd    = glGetUniformLocation(g_prog_post, "uSceneDepth");
            g_loc_p_gr    = glGetUniformLocation(g_prog_post, "uGodRays");
            g_loc_p_fx    = glGetUniformLocation(g_prog_post, "uFxOn");
            g_loc_p_bpar  = glGetUniformLocation(g_prog_post, "uBloomParams");
            g_loc_p_grt   = glGetUniformLocation(g_prog_post, "uGrTint");
            g_loc_p_sund  = glGetUniformLocation(g_prog_post, "uSunDirView");
            g_loc_p_sunm  = glGetUniformLocation(g_prog_post, "uSunMisc");
            g_loc_p_proj  = glGetUniformLocation(g_prog_post, "uProjParams");
            g_loc_p_projz = glGetUniformLocation(g_prog_post, "uProjZ");
            g_loc_p_sctex = glGetUniformLocation(g_prog_post, "uSceneTexel");
            g_loc_p_grtex = glGetUniformLocation(g_prog_post, "uGrTexel");
            g_loc_p_rpar   = glGetUniformLocation(g_prog_post, "uReflParams");
            g_loc_p_rfog   = glGetUniformLocation(g_prog_post, "uReflFog");
            g_loc_p_rmask  = glGetUniformLocation(g_prog_post, "uReflMask");
            g_loc_p_shn    = glGetUniformLocation(g_prog_post, "uShadowNear");
            g_loc_p_ton    = glGetUniformLocation(g_prog_post, "uToShadowNear");
            g_loc_p_rextra = glGetUniformLocation(g_prog_post, "uReflExtra");
        }
    }
    return g_prog_post != 0;
}

static void draw_post_quad(void) {
    for (int i = 1; i < MAX_SAVED_AT; i++) glDisableVertexAttribArray((GLuint)i);
    glBindBuffer(GL_ARRAY_BUFFER, g_quad_vbo);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, (const void *)0);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
}

struct SavedGL {
    GLint prog, fbo, vbo, ebo, act_tex;
    GLint tex2d[MAX_SAVED_TEX];
    GLint vp[4];
    GLint sc_box[4];
    GLboolean sc_on, blend_on, depth_on, cull_on, poly_on, dmask, cmask[4];
    GLint dfunc, cull_mode, front_face;
    GLint b_srgb, b_drgb, b_sa, b_da, b_eqrgb, b_eqa;
    GLfloat poly_f, poly_u;
    struct SavedAttr attr[MAX_SAVED_AT];
};

static void save_gl_state(struct SavedGL *s) {
    memset(s, 0, sizeof(*s));
    glGetIntegerv(GL_CURRENT_PROGRAM, &s->prog);
    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &s->fbo);
    glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &s->vbo);
    glGetIntegerv(GL_ELEMENT_ARRAY_BUFFER_BINDING, &s->ebo);
    glGetIntegerv(GL_ACTIVE_TEXTURE, &s->act_tex);
    glGetIntegerv(GL_VIEWPORT, s->vp);
    glGetIntegerv(GL_SCISSOR_BOX, s->sc_box);
    s->sc_on    = glIsEnabled(GL_SCISSOR_TEST);
    s->blend_on = glIsEnabled(GL_BLEND);
    s->depth_on = glIsEnabled(GL_DEPTH_TEST);
    s->cull_on  = glIsEnabled(GL_CULL_FACE);
    s->poly_on  = glIsEnabled(GL_POLYGON_OFFSET_FILL);
    glGetBooleanv(GL_DEPTH_WRITEMASK, &s->dmask);
    glGetBooleanv(GL_COLOR_WRITEMASK, s->cmask);
    glGetIntegerv(GL_DEPTH_FUNC, &s->dfunc);
    glGetIntegerv(GL_CULL_FACE_MODE, &s->cull_mode);
    glGetIntegerv(GL_FRONT_FACE, &s->front_face);
    glGetIntegerv(GL_BLEND_SRC_RGB, &s->b_srgb);
    glGetIntegerv(GL_BLEND_DST_RGB, &s->b_drgb);
    glGetIntegerv(GL_BLEND_SRC_ALPHA, &s->b_sa);
    glGetIntegerv(GL_BLEND_DST_ALPHA, &s->b_da);
    glGetIntegerv(GL_BLEND_EQUATION_RGB, &s->b_eqrgb);
    glGetIntegerv(GL_BLEND_EQUATION_ALPHA, &s->b_eqa);
    glGetFloatv(GL_POLYGON_OFFSET_FACTOR, &s->poly_f);
    glGetFloatv(GL_POLYGON_OFFSET_UNITS, &s->poly_u);

    for (int i = 0; i < MAX_SAVED_TEX; i++) {
        glActiveTexture((GLenum)(GL_TEXTURE0 + i));
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &s->tex2d[i]);
    }
    glActiveTexture((GLenum)s->act_tex);

    for (int i = 0; i < MAX_SAVED_AT; i++) {
        glGetVertexAttribiv((GLuint)i, GL_VERTEX_ATTRIB_ARRAY_ENABLED, &s->attr[i].enabled);
        glGetVertexAttribiv((GLuint)i, GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING, &s->attr[i].vbo);
        glGetVertexAttribiv((GLuint)i, GL_VERTEX_ATTRIB_ARRAY_SIZE, &s->attr[i].size);
        glGetVertexAttribiv((GLuint)i, GL_VERTEX_ATTRIB_ARRAY_TYPE, &s->attr[i].type);
        glGetVertexAttribiv((GLuint)i, GL_VERTEX_ATTRIB_ARRAY_NORMALIZED, &s->attr[i].norm);
        glGetVertexAttribiv((GLuint)i, GL_VERTEX_ATTRIB_ARRAY_STRIDE, &s->attr[i].stride);
        glGetVertexAttribPointerv((GLuint)i, GL_VERTEX_ATTRIB_ARRAY_POINTER, &s->attr[i].ptr);
    }
}

static void restore_gl_state(const struct SavedGL *s) {
    glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)s->fbo);
    if (g_sys_Viewport) g_sys_Viewport(s->vp[0], s->vp[1], s->vp[2], s->vp[3]);
    else glViewport(s->vp[0], s->vp[1], s->vp[2], s->vp[3]);
    glScissor(s->sc_box[0], s->sc_box[1], s->sc_box[2], s->sc_box[3]);
    if (s->sc_on) glEnable(GL_SCISSOR_TEST); else glDisable(GL_SCISSOR_TEST);
    if (s->blend_on) glEnable(GL_BLEND); else glDisable(GL_BLEND);
    glBlendFuncSeparate((GLenum)s->b_srgb, (GLenum)s->b_drgb, (GLenum)s->b_sa, (GLenum)s->b_da);
    glBlendEquationSeparate((GLenum)s->b_eqrgb, (GLenum)s->b_eqa);
    if (s->depth_on) glEnable(GL_DEPTH_TEST); else glDisable(GL_DEPTH_TEST);
    glDepthFunc((GLenum)s->dfunc);
    glDepthMask(s->dmask);
    glColorMask(s->cmask[0], s->cmask[1], s->cmask[2], s->cmask[3]);
    if (s->cull_on) glEnable(GL_CULL_FACE); else glDisable(GL_CULL_FACE);
    glCullFace((GLenum)s->cull_mode);
    glFrontFace((GLenum)s->front_face);
    if (s->poly_on) glEnable(GL_POLYGON_OFFSET_FILL); else glDisable(GL_POLYGON_OFFSET_FILL);
    glPolygonOffset(s->poly_f, s->poly_u);

    for (int i = 0; i < MAX_SAVED_TEX; i++) {
        glActiveTexture((GLenum)(GL_TEXTURE0 + i));
        glBindTexture(GL_TEXTURE_2D, (GLuint)s->tex2d[i]);
    }
    glActiveTexture((GLenum)s->act_tex);

    for (int i = 0; i < MAX_SAVED_AT; i++) {
        glBindBuffer(GL_ARRAY_BUFFER, (GLuint)s->attr[i].vbo);
        if (s->attr[i].size >= 1 && s->attr[i].size <= 4 && s->attr[i].type != 0) {
            glVertexAttribPointer((GLuint)i, s->attr[i].size, (GLenum)s->attr[i].type,
                                  (GLboolean)s->attr[i].norm, s->attr[i].stride, s->attr[i].ptr);
        }
        if (s->attr[i].enabled) glEnableVertexAttribArray((GLuint)i);
        else glDisableVertexAttribArray((GLuint)i);
    }

    glBindBuffer(GL_ARRAY_BUFFER, (GLuint)s->vbo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, (GLuint)s->ebo);
    glUseProgram((GLuint)s->prog);
}

/* ---------- Draw replay helper ---------- */

static void draw_depth_list(const struct DepthRT *rt, const struct DepthProgs *dp,
                            const float vp_mat[16], const struct FrustumP *frustum, int is_shadow) {
    glBindFramebuffer(GL_FRAMEBUFFER, rt->fbo);
    if (g_sys_Viewport) g_sys_Viewport(0, 0, rt->w, rt->h);
    else glViewport(0, 0, rt->w, rt->h);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_BLEND);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glDepthMask(GL_TRUE);

    if (rt->fmt == DFMT_RGB24) {
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
        glClearDepthf(1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    } else {
        glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
        glClearDepthf(1.0f);
        glClear(GL_DEPTH_BUFFER_BIT);
    }

    if (is_shadow) {
        if (g_sh_cull == 0) glDisable(GL_CULL_FACE);
        else {
            glEnable(GL_CULL_FACE);
            glCullFace(g_sh_cull == 2 ? GL_FRONT : GL_BACK);
        }
        glEnable(GL_POLYGON_OFFSET_FILL);
        glPolygonOffset(g_sh_poly_f, g_sh_poly_u);
    } else {
        glDisable(GL_CULL_FACE);
        glDisable(GL_POLYGON_OFFSET_FILL);
    }

    for (int i = 2; i < MAX_SAVED_AT; i++) glDisableVertexAttribArray((GLuint)i);
    glActiveTexture(GL_TEXTURE0);

    GLuint active_p = 0;
    GLuint active_tex = 0;
    GLuint active_vbo = 0;
    GLuint active_ebo = 0;
    int uv_enabled = 0;

    if (is_shadow) { g_ds_ok = g_ds_inv = g_ds_vbo = g_ds_ebo = g_ds_skin = g_ds_bmask = g_ds_blend = g_ds_frust = g_ds_fx = g_ds_alp = 0; }
    for (int i = 0; i < g_rec_cnt; i++) {
        const struct DrawRec *dr = &g_rec[i];
        if (!dr->valid || dr->count <= 0) { if (is_shadow) g_ds_inv++; continue; }
        if (!dr->pos.vbo) { if (is_shadow) g_ds_vbo++; continue; }
        if (dr->is_indexed && !dr->ebo) { if (is_shadow) g_ds_ebo++; continue; }
        if (dr->role == ROLE_WORLD_SKIN && !g_sh_cast_skin) { if (is_shadow) g_ds_skin++; continue; }
        if (dr->blend_on && !dr->depth_mask) { if (is_shadow) g_ds_bmask++; continue; }
        if (is_shadow && dr->blend_on && g_sh_skip_blend) { g_ds_blend++; continue; }

        struct FrustumP df;
        if (!extract_frustum_from_mvp(dr->raw_mvp, &df, 0)) { if (is_shadow) g_ds_frust++; continue; }
        if (gf_abs(df.fx - frustum->fx) / frustum->fx > 0.10f ||
            gf_abs(df.fy - frustum->fy) / frustum->fy > 0.10f) { if (is_shadow) g_ds_fx++; continue; }

        int use_alpha = 0;
        if (dr->role == ROLE_ALPHA) {
            if (is_shadow && !g_sh_cast_alpha) { g_ds_alp++; continue; }
            if (dr->has_uv && dr->diff_tex != 0 && dr->uv.vbo != 0) use_alpha = 1;
            else if (g_sh_skip_alpha_nocut) { if (is_shadow) g_ds_alp++; continue; }
        }

        float vm[16], mvp[16];
        recover_vm_from_mvp(dr->raw_mvp, frustum, vm);
        mat4_mul(vp_mat, vm, mvp);

        GLuint want_p = use_alpha ? dp->alpha : dp->solid;
        if (active_p != want_p) {
            glUseProgram(want_p);
            active_p = want_p;
            if (use_alpha) {
                glUniform1i(dp->a_tex, 0);
                glUniform1f(dp->a_cut, g_sh_alpha_cut);
                glEnableVertexAttribArray(0);
                glEnableVertexAttribArray(1);
                uv_enabled = 1;
            } else {
                glEnableVertexAttribArray(0);
                if (uv_enabled) {
                    glDisableVertexAttribArray(1);
                    uv_enabled = 0;
                }
            }
        }

        GLint loc_mvp = use_alpha ? dp->a_mvp : dp->s_mvp;
        if (g_sys_UniformMatrix4fv) g_sys_UniformMatrix4fv(loc_mvp, 1, GL_FALSE, mvp);
        else glUniformMatrix4fv(loc_mvp, 1, GL_FALSE, mvp);

        if (active_vbo != dr->pos.vbo) {
            glBindBuffer(GL_ARRAY_BUFFER, dr->pos.vbo);
            active_vbo = dr->pos.vbo;
        }
        glVertexAttribPointer(0, dr->pos.size, dr->pos.type, dr->pos.norm, dr->pos.stride, dr->pos.ptr);

        if (use_alpha) {
            if (active_vbo != dr->uv.vbo) {
                glBindBuffer(GL_ARRAY_BUFFER, dr->uv.vbo);
                active_vbo = dr->uv.vbo;
            }
            glVertexAttribPointer(1, dr->uv.size, dr->uv.type, dr->uv.norm, dr->uv.stride, dr->uv.ptr);
            if (active_tex != dr->diff_tex) {
                glBindTexture(GL_TEXTURE_2D, dr->diff_tex);
                active_tex = dr->diff_tex;
            }
        }

        if (is_shadow) g_ds_ok++;
        if (dr->is_indexed) {
            if (active_ebo != dr->ebo) {
                glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, dr->ebo);
                active_ebo = dr->ebo;
            }
            glDrawElements(dr->mode, dr->count, dr->idx_type, dr->indices);
        } else {
            glDrawArrays(dr->mode, dr->first, dr->count);
        }
    }
}

/* ---------- Main Same-Frame 3-Pass Deferred Shadow Composite ---------- */

#if REFL_MASK_ENABLED
static void destroy_refl_mask_rt(struct ReflMaskRT *rt) {
    if (rt->fbo) { glDeleteFramebuffers(1, &rt->fbo); rt->fbo = 0; }
    if (rt->tex) { glDeleteTextures(1, &rt->tex); rt->tex = 0; }
    if (rt->rbo_depth) { glDeleteRenderbuffers(1, &rt->rbo_depth); rt->rbo_depth = 0; }
    rt->w = 0; rt->h = 0;
}

static int ensure_refl_mask_rt(struct ReflMaskRT *rt, int w, int h) {
    if (w < 64) w = 64;
    if (h < 64) h = 64;
    if (w > g_max_tex_size) w = g_max_tex_size;
    if (h > g_max_tex_size) h = g_max_tex_size;
    if (rt->fbo && rt->w == w && rt->h == h) return 1;

    destroy_refl_mask_rt(rt);
    glGenFramebuffers(1, &rt->fbo);
    glGenTextures(1, &rt->tex);
    glBindFramebuffer(GL_FRAMEBUFFER, rt->fbo);
    glBindTexture(GL_TEXTURE_2D, rt->tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, rt->tex, 0);

    glGenRenderbuffers(1, &rt->rbo_depth);
    glBindRenderbuffer(GL_RENDERBUFFER, rt->rbo_depth);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, w, h);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rt->rbo_depth);

    GLenum st = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (st != GL_FRAMEBUFFER_COMPLETE) {
        destroy_refl_mask_rt(rt);
        return 0;
    }
    rt->w = w; rt->h = h;
    return 1;
}

static int ensure_refl_mask_prog(void) {
    if (g_prog_rmask) return 1;
    g_prog_rmask = link_internal_prog(VS_DEPTH_SOLID, FS_REFL_MASK, "aPos", NULL, "refl_mask");
    if (g_prog_rmask) {
        g_loc_rm_mvp   = glGetUniformLocation(g_prog_rmask, "uMVP");
        g_loc_rm_depth = glGetUniformLocation(g_prog_rmask, "uSceneDepth");
        g_loc_rm_projz = glGetUniformLocation(g_prog_rmask, "uProjZ");
        g_loc_rm_opts  = glGetUniformLocation(g_prog_rmask, "uMaskOpts");
        g_loc_rm_val   = glGetUniformLocation(g_prog_rmask, "uMaskVal");
    }
    return g_prog_rmask != 0;
}

static void refl_kind_val(int kind, float out[4]) {
    switch (kind) {
        case REFL_KIND_WATER:      out[0] = 1.00f; out[1] = 0.95f; out[2] = 1.00f; out[3] = 1.0f; break;
        case REFL_KIND_GLASS:      out[0] = 1.00f; out[1] = 0.94f; out[2] = 1.00f; out[3] = 1.0f; break;
        case REFL_KIND_GLOSS:      out[0] = 0.72f; out[1] = 0.65f; out[2] = 0.78f; out[3] = 1.0f; break;
        case REFL_KIND_RUST_GLOSS: out[0] = 0.42f; out[1] = 0.38f; out[2] = 0.45f; out[3] = 1.0f; break;
        default:                   out[0] = 0.00f; out[1] = 0.00f; out[2] = 0.00f; out[3] = 0.0f; break;
    }
}

static void draw_refl_mask_list(const struct ReflMaskRT *rt, const struct DepthRT *sc,
                                const float vp_mat[16], const struct FrustumP *frustum,
                                int sc_is_rgb) {
    glBindFramebuffer(GL_FRAMEBUFFER, rt->fbo);
    if (g_sys_Viewport) g_sys_Viewport(0, 0, rt->w, rt->h);
    else glViewport(0, 0, rt->w, rt->h);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glDisable(GL_POLYGON_OFFSET_FILL);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glDepthMask(GL_TRUE);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glClearDepthf(1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    for (int i = 1; i < MAX_SAVED_AT; i++) glDisableVertexAttribArray((GLuint)i);
    glEnableVertexAttribArray(0);
    glUseProgram(g_prog_rmask);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, sc->tex);
    glUniform1i(g_loc_rm_depth, 0);
    glUniform2f(g_loc_rm_projz, frustum->p22, frustum->p23);
    glUniform4f(g_loc_rm_opts, sc_is_rgb ? 1.0f : 0.0f,
                1.0f / (float)rt->w, 1.0f / (float)rt->h, 0.0f);

    GLuint active_vbo = 0;
    GLuint active_ebo = 0;
    int cur_kind = -1;
    int cur_dmask = 1;
    int drawn = 0;

    for (int pass_b = 0; pass_b < 2; pass_b++) {
        for (int i = 0; i < g_rec_cnt; i++) {
            const struct DrawRec *dr = &g_rec[i];
            if (!dr->valid || dr->count <= 0) continue;
            if (dr->refl_kind <= REFL_KIND_NONE) continue;
            if (!dr->pos.vbo) continue;
            if (dr->is_indexed && !dr->ebo) continue;

            int is_bl = (dr->blend_on && !dr->depth_mask);
            if ((pass_b == 0 && is_bl) || (pass_b == 1 && !is_bl)) continue;

            struct FrustumP df;
            if (!extract_frustum_from_mvp(dr->raw_mvp, &df, 0)) continue;
            if (gf_abs(df.fx - frustum->fx) / frustum->fx > 0.10f ||
                gf_abs(df.fy - frustum->fy) / frustum->fy > 0.10f) continue;

            int want_dmask = is_bl ? 0 : 1;
            if (cur_dmask != want_dmask) {
                glDepthMask(want_dmask ? GL_TRUE : GL_FALSE);
                cur_dmask = want_dmask;
            }
            if (cur_kind != dr->refl_kind) {
                float mv[4];
                refl_kind_val(dr->refl_kind, mv);
                glUniform4f(g_loc_rm_val, mv[0], mv[1], mv[2], mv[3]);
                cur_kind = dr->refl_kind;
            }

            float vm[16], mvp[16];
            recover_vm_from_mvp(dr->raw_mvp, frustum, vm);
            mat4_mul(vp_mat, vm, mvp);
            if (g_sys_UniformMatrix4fv) g_sys_UniformMatrix4fv(g_loc_rm_mvp, 1, GL_FALSE, mvp);
            else glUniformMatrix4fv(g_loc_rm_mvp, 1, GL_FALSE, mvp);

            if (active_vbo != dr->pos.vbo) {
                glBindBuffer(GL_ARRAY_BUFFER, dr->pos.vbo);
                active_vbo = dr->pos.vbo;
            }
            glVertexAttribPointer(0, dr->pos.size, dr->pos.type, dr->pos.norm, dr->pos.stride, dr->pos.ptr);

            if (dr->is_indexed) {
                if (active_ebo != dr->ebo) {
                    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, dr->ebo);
                    active_ebo = dr->ebo;
                }
                glDrawElements(dr->mode, dr->count, dr->idx_type, dr->indices);
            } else {
                glDrawArrays(dr->mode, dr->first, dr->count);
            }
            drawn++;
        }
    }
    g_refl_mask_draws = drawn;
}
#endif

static void build_light_vp(const float sun_v[3], float range, float depth, float focus_fwd, float out[16]) {
    float focus[3] = { 0.0f, 0.0f, -(focus_fwd < 6.0f ? 6.0f : focus_fwd) };
    float half_d = depth * 0.5f;
    float eye[3] = {
        focus[0] + sun_v[0] * half_d,
        focus[1] + sun_v[1] * half_d,
        focus[2] + sun_v[2] * half_d
    };
    float up[3] = { 0.0f, 1.0f, 0.0f };
    if (gf_abs(sun_v[1]) > 0.92f) { up[0] = 1.0f; up[1] = 0.0f; up[2] = 0.0f; }

    float lv[16], lp[16];
    mat4_lookat(eye, focus, up, lv);
    mat4_ortho(-range, range, -range, range, 0.5f, depth + 20.0f, lp);
    mat4_mul(lp, lv, out);
}

static void run_deferred_shadow_composite(const char *trigger_name) {
    int want_shadow = (g_shadow_mode > 0);
    int want_depth_post = need_post_depth();
    if (!g_cfg_enabled || (!want_shadow && !want_depth_post) || g_in_pass || g_frame_composited) return;
    if (g_rec_cnt < 3 || g_world_draws < 3) return;

    GLint vp_x = (g_scene_vp_valid && g_scene_vp[2] >= 400) ? g_scene_vp[0] : g_vp_x;
    GLint vp_y = (g_scene_vp_valid && g_scene_vp[2] >= 400) ? g_scene_vp[1] : g_vp_y;
    GLint vp_w = (g_scene_vp_valid && g_scene_vp[2] >= 400) ? g_scene_vp[2] : g_vp_w;
    GLint vp_h = (g_scene_vp_valid && g_scene_vp[3] >= 240) ? g_scene_vp[3] : g_vp_h;
    if (g_max_vp_w >= 400 && g_max_vp_h >= 240 && vp_w < g_max_vp_w) {
        vp_x = 0; vp_y = 0; vp_w = g_max_vp_w; vp_h = g_max_vp_h;
    }
    if (vp_w < 400 || vp_h < 240) return;
    if (g_max_vp_w >= 400 && vp_w * 4 < g_max_vp_w * 3) return;

    g_in_pass = 1;
    double t0 = now_ms();

    struct SavedGL sv;
    save_gl_state(&sv);

    struct FrustumP frustum;
    int fvotes = consensus_frustum(&frustum);
    if (fvotes < 2) goto done;

    (void)ensure_internal_base();
    if (want_shadow && !g_prog_comp) goto done;

    int sc_w = vp_w / g_scene_depth_scale;
    int sc_h = vp_h / g_scene_depth_scale;
    if (g_rt_3d_active && sv.fbo == (GLint)g_rt_3d.fbo) {
        if (g_rt_3d.w < sc_w) sc_w = g_rt_3d.w;
        if (g_rt_3d.h < sc_h) sc_h = g_rt_3d.h;
    }
    if (!ensure_depth_rt(&g_rt_scene, sc_w, sc_h, DFMT_NONE)) goto done;
    int sc_is_rgb = (g_rt_scene.fmt == DFMT_RGB24);
    struct DepthProgs *dp_sc = sc_is_rgb ? &g_dp_rgb : &g_dp_hw;
    if (!ensure_depth_progs(dp_sc, sc_is_rgb)) goto done;

    float sun_v[3], sun_raw[3];
    const char *sun_src = resolve_sun_view(&frustum, sun_v, sun_raw);

    float p_mat[16];
    build_persp_from_frustum(&frustum, p_mat);

    /* Pass 1: Same-frame Scene Depth */
    draw_depth_list(&g_rt_scene, dp_sc, p_mat, &frustum, 0);

    g_post_frame = g_frame_no;
    g_post_frustum = frustum;
    memcpy(g_post_sun_v, sun_v, sizeof(g_post_sun_v));
    g_post_sun_raw_z = sun_raw[2];
    g_post_sc_rgb = sc_is_rgb;
    g_post_has_sh = 0;
    g_post_has_mask = 0;
    g_refl_mask_draws = 0;
#if REFL_MASK_ENABLED
    if (g_refl_on && (g_refl_str > 0.002f || g_refl_spec > 0.002f)) {
        int mw = sc_w / REFL_MASK_SCALE;
        int mh = sc_h / REFL_MASK_SCALE;
        if (mw < 64) mw = 64;
        if (mh < 64) mh = 64;
        if (ensure_refl_mask_rt(&g_rt_refl_mask, mw, mh) && ensure_refl_mask_prog()) {
            draw_refl_mask_list(&g_rt_refl_mask, &g_rt_scene, p_mat, &frustum, sc_is_rgb);
            g_post_has_mask = 1;
        }
    }
#endif

    if (!want_shadow) {
        g_frame_composited = 1;
        goto done;
    }

    if (!ensure_depth_rt(&g_rt_sh_near, g_sh_size, g_sh_size, DFMT_NONE)) goto done;
    int use_far = g_sh_far_on;
    if (use_far && !ensure_depth_rt(&g_rt_sh_far, g_sh_far_size, g_sh_far_size, g_rt_sh_near.fmt)) {
        use_far = 0;
    }
    int sh_is_rgb = (g_rt_sh_near.fmt == DFMT_RGB24);
    struct DepthProgs *dp_sh = sh_is_rgb ? &g_dp_rgb : &g_dp_hw;
    if (!ensure_depth_progs(dp_sh, sh_is_rgb)) goto done;

    float l_near_vp[16], l_far_vp[16];
    build_light_vp(sun_v, g_sh_range, g_sh_depth, g_sh_focus, l_near_vp);
    if (use_far) {
        build_light_vp(sun_v, g_sh_far_range, g_sh_far_depth, g_sh_far_focus, l_far_vp);
    } else {
        mat4_identity(l_far_vp);
    }

    /* Pass 2: Same-frame Light Shadow Map(s) */
    draw_depth_list(&g_rt_sh_near, dp_sh, l_near_vp, &frustum, 1);
    if (use_far) {
        draw_depth_list(&g_rt_sh_far, dp_sh, l_far_vp, &frustum, 1);
    }
    memcpy(g_post_to_near, l_near_vp, sizeof(g_post_to_near));
    memcpy(g_post_to_far,  l_far_vp,  sizeof(g_post_to_far));
    g_post_use_far = use_far;
    g_post_sh_rgb  = sh_is_rgb;
    g_post_has_sh  = 1;

    /* Pass 3: Full-screen multiplicative deferred composite onto game FBO */
    glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)sv.fbo);
    if (g_rt_3d_active && sv.fbo == (GLint)g_rt_3d.fbo) {
        if (g_sys_Viewport) g_sys_Viewport(0, 0, g_rt_3d.w, g_rt_3d.h);
        else glViewport(0, 0, g_rt_3d.w, g_rt_3d.h);
    } else {
        if (g_sys_Viewport) g_sys_Viewport(vp_x, vp_y, vp_w, vp_h);
        else glViewport(vp_x, vp_y, vp_w, vp_h);
    }
    glDisable(GL_SCISSOR_TEST);
    glScissor(0, 0, g_max_vp_w > 0 ? g_max_vp_w : vp_w, g_max_vp_h > 0 ? g_max_vp_h : vp_h);
    glDisable(GL_DEPTH_TEST);
    glDepthMask(GL_FALSE);
    glDisable(GL_CULL_FACE);
    glDisable(GL_POLYGON_OFFSET_FILL);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_FALSE);
    glEnable(GL_BLEND);
    glBlendEquation(GL_FUNC_ADD);
    glBlendFunc(GL_DST_COLOR, GL_ZERO);

    glUseProgram(g_prog_comp);
    glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, g_rt_scene.tex);
    glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, g_rt_sh_near.tex);
    glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D, use_far ? g_rt_sh_far.tex : g_rt_sh_near.tex);

    glUniform1i(g_loc_c_scene_d, 0);
    glUniform1i(g_loc_c_sh_near, 1);
    glUniform1i(g_loc_c_sh_far, 2);
    if (g_sys_UniformMatrix4fv) {
        g_sys_UniformMatrix4fv(g_loc_c_to_near, 1, GL_FALSE, l_near_vp);
        g_sys_UniformMatrix4fv(g_loc_c_to_far, 1, GL_FALSE, l_far_vp);
    } else {
        glUniformMatrix4fv(g_loc_c_to_near, 1, GL_FALSE, l_near_vp);
        glUniformMatrix4fv(g_loc_c_to_far, 1, GL_FALSE, l_far_vp);
    }
    glUniform4f(g_loc_c_proj, frustum.fx, frustum.fy, frustum.cx, frustum.cy);
    glUniform2f(g_loc_c_projz, frustum.p22, frustum.p23);
    glUniform3f(g_loc_c_sun, sun_v[0], sun_v[1], sun_v[2]);
    glUniform2f(g_loc_c_sctex, 1.0f / (float)g_rt_scene.w, 1.0f / (float)g_rt_scene.h);
    glUniform2f(g_loc_c_shtex, 1.0f / (float)g_rt_sh_near.w, 1.0f / (float)(use_far ? g_rt_sh_far.w : g_rt_sh_near.w));
    glUniform4f(g_loc_c_shpar, g_sh_str, g_sh_bias, g_sh_bias_scale, g_sh_normal_off);
    glUniform4f(g_loc_c_shopts,
                use_far ? 1.0f : 0.0f,
                (float)g_sh_pcf,
                sc_is_rgb ? 1.0f : 0.0f,
                sh_is_rgb ? 1.0f : 0.0f);
    float fade_d = g_fog_on ? gf_min(g_sh_fade_dist, g_fog_end) : g_sh_fade_dist;
    glUniform4f(g_loc_c_shex, g_sh_tint, g_sh_lift, fade_d, (float)g_shadow_mode);
    {
        float ao_s = g_ssao_str < 0.0f ? 0.0f : (g_ssao_str > 2.0f ? 2.0f : g_ssao_str);
        float ao_r = g_ssao_rad < 0.08f ? 0.08f : (g_ssao_rad > 3.0f ? 3.0f : g_ssao_rad);
        glUniform3f(g_loc_c_ssao, g_ssao_on ? 1.0f : 0.0f, ao_s, ao_r);
    }

    for (int i = 1; i < MAX_SAVED_AT; i++) glDisableVertexAttribArray((GLuint)i);
    glBindBuffer(GL_ARRAY_BUFFER, g_quad_vbo);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, (const void *)0);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

    if (g_fog_on && g_prog_fog && g_fog_density > 0.005f) {
        float f_span = g_fog_end - g_fog_start;
        if (f_span < 1.0f) f_span = 1.0f;
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glUseProgram(g_prog_fog);
        glUniform1i(g_loc_f_scene_d, 0);
        glUniform2f(g_loc_f_projz, frustum.p22, frustum.p23);
        glUniform4f(g_loc_f_range, g_fog_start, 1.0f / f_span, g_fog_density, g_fog_curve);
        glUniform4f(g_loc_f_color, g_fog_r, g_fog_g, g_fog_b, sc_is_rgb ? 1.0f : 0.0f);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    }

    g_frame_composited = 1;
    if (strcmp(trigger_name, "ui") == 0) g_ui_triggers++;
    else g_swap_triggers++;

    {
        double ms = now_ms() - t0;
        if (g_frame_no == 2 || g_frame_no == 15 || g_frame_no == 60 || (g_frame_no % 120) == 0) {
            char msg[384];
            snprintf(msg, sizeof(msg),
                     "v3-hb f=%u trig=%s ms=%.2f rec=%d w=%d fv=%d fmt=%s/%s sc=%dx%d sh=%d far=%d sun=%s raw=(%.2f,%.2f,%.2f) v=(%.2f,%.2f,%.2f) p=(%.2f,%.2f n=%.2f f=%.0f) ui=%u sw=%u",
                     g_frame_no, trigger_name, ms, g_rec_cnt, g_world_draws, fvotes,
                     fmt_name(g_rt_scene.fmt), fmt_name(g_rt_sh_near.fmt),
                     g_rt_scene.w, g_rt_scene.h, g_rt_sh_near.w, use_far ? g_rt_sh_far.w : 0,
                     sun_src, sun_raw[0], sun_raw[1], sun_raw[2],
                     sun_v[0], sun_v[1], sun_v[2],
                     frustum.fx, frustum.fy, frustum.near_z, frustum.far_z,
                     g_ui_triggers, g_swap_triggers);
            glog(msg);
            { char dm[192]; snprintf(dm, sizeof(dm), "v3-ds f=%u ok=%d inv=%d vbo=%d ebo=%d skin=%d bmask=%d blend=%d frust=%d fx=%d alp=%d", g_frame_no, g_ds_ok, g_ds_inv, g_ds_vbo, g_ds_ebo, g_ds_skin, g_ds_bmask, g_ds_blend, g_ds_frust, g_ds_fx, g_ds_alp); glog(dm); }
        }
    }

done:
    restore_gl_state(&sv);
    g_in_pass = 0;
}

static void resolve_3d_fbo(const char *tag) {
    if (!g_rt_3d_active || g_in_pass) return;
    int fw = g_rt_3d_full_w > 0 ? g_rt_3d_full_w : g_vp_w;
    int fh = g_rt_3d_full_h > 0 ? g_rt_3d_full_h : g_vp_h;
    int rw = g_rt_3d.w, rh = g_rt_3d.h;
    g_in_pass = 1;
    double pt0 = now_ms();
    int do_bloom = 0, do_gr = 0, do_sun = 0, do_refl = 0, do_mask = 0, do_sh_gate = 0;
    int run_gr2d = 0, run_gr3d = 0;
    float gr_w2d = 0.0f, gr_w3d = 0.0f;
    float sun_uv[2] = { 0.5f, 0.5f }, sun_fwd = 0.0f, sun_vis = 0.0f;
    struct SavedGL sv;
    save_gl_state(&sv);
    GLint prev_tex4 = 0;
    glActiveTexture(GL_TEXTURE4);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &prev_tex4);
    glActiveTexture((GLenum)sv.act_tex);

    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);
    glDepthMask(GL_FALSE);
    glDisable(GL_CULL_FACE);
    glDisable(GL_POLYGON_OFFSET_FILL);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);

    int do_post = need_post_fx() && ensure_post_progs();
    if (do_post) {
        int has_depth = (g_post_frame == g_frame_no && g_rt_scene.tex != 0 && g_post_frustum.valid);
        do_bloom = g_bloom_on && g_bloom_str > 0.002f && g_prog_bext && g_prog_blur;
        int has_sh = has_depth && g_post_has_sh && (g_rt_sh_near.tex != 0);
        do_sun     = g_sun_on && g_sun_str > 0.002f && has_depth;
        do_mask    = g_post_has_mask && (g_rt_refl_mask.tex != 0);
        do_sh_gate = has_sh;
        do_refl    = g_refl_on && (g_refl_str > 0.002f || g_refl_spec > 0.002f) && has_depth;
        if (do_mask && g_refl_mask_draws == 0) do_refl = 0;

        if (has_depth) compute_sun_screen(&g_post_frustum, g_post_sun_v, sun_uv, &sun_fwd, &sun_vis);
        if (sun_vis <= 0.001f) { do_sun = 0; }
        if (g_godrays_on && has_depth) {
            float edge_s = gf_max(gf_abs(sun_uv[0] - 0.5f), gf_abs(sun_uv[1] - 0.5f));
            gr_w2d = post_smoothstep(0.04f, 0.22f, sun_fwd) * (1.0f - post_smoothstep(0.60f, 1.35f, edge_s));
            gr_w3d = has_sh ? (1.0f - gr_w2d) : 0.0f;
            run_gr2d = (g_godrays_str > 0.002f && gr_w2d > 0.01f && g_prog_gr_occ && g_prog_gr_rad);
            run_gr3d = (g_gr_3d_str > 0.002f && has_sh && gr_w3d > 0.02f && g_prog_gr);
            do_gr = run_gr2d || run_gr3d;
        }

        float elev = gf_clamp(gf_abs(g_post_sun_raw_z), 0.0f, 1.0f);
        float warm = 1.0f - post_smoothstep(0.12f, 0.60f, elev);
        float sr = 1.00f;
        float sg = 0.95f - 0.18f * warm;
        float sb = 0.86f - 0.30f * warm;

        if (do_bloom) {
            int bw0 = rw / 4; if (bw0 < 32) bw0 = 32;
            int bh0 = rh / 4; if (bh0 < 32) bh0 = 32;
            int bw1 = rw / 8; if (bw1 < 16) bw1 = 16;
            int bh1 = rh / 8; if (bh1 < 16) bh1 = 16;
            if (ensure_post_rt(&g_rt_b0, bw0, bh0) &&
                ensure_post_rt(&g_rt_b1, bw1, bh1) &&
                ensure_post_rt(&g_rt_b2, bw1, bh1)) {
                C_ORIG(BindFramebuffer, GL_FRAMEBUFFER, g_rt_b0.fbo);
                if (g_sys_Viewport) g_sys_Viewport(0, 0, g_rt_b0.w, g_rt_b0.h);
                else C_ORIG(Viewport, 0, 0, g_rt_b0.w, g_rt_b0.h);
                glUseProgram(g_prog_bext);
                glActiveTexture(GL_TEXTURE0);
                glBindTexture(GL_TEXTURE_2D, g_rt_3d.tex);
                glUniform1i(g_loc_be_tex, 0);
                glUniform2f(g_loc_be_texel, 1.0f / (float)rw, 1.0f / (float)rh);
                glUniform4f(g_loc_be_par, g_bloom_thresh, g_bloom_knee, 1.35f, 0.0f);
                draw_post_quad();

                C_ORIG(BindFramebuffer, GL_FRAMEBUFFER, g_rt_b1.fbo);
                if (g_sys_Viewport) g_sys_Viewport(0, 0, g_rt_b1.w, g_rt_b1.h);
                else C_ORIG(Viewport, 0, 0, g_rt_b1.w, g_rt_b1.h);
                glUseProgram(g_prog_blur);
                glBindTexture(GL_TEXTURE_2D, g_rt_b0.tex);
                glUniform1i(g_loc_bl_tex, 0);
                glUniform2f(g_loc_bl_off, 1.5f / (float)g_rt_b0.w, 1.5f / (float)g_rt_b0.h);
                draw_post_quad();

                C_ORIG(BindFramebuffer, GL_FRAMEBUFFER, g_rt_b2.fbo);
                glBindTexture(GL_TEXTURE_2D, g_rt_b1.tex);
                glUniform2f(g_loc_bl_off, 1.5f / (float)g_rt_b1.w, 1.5f / (float)g_rt_b1.h);
                draw_post_quad();

                C_ORIG(BindFramebuffer, GL_FRAMEBUFFER, g_rt_b1.fbo);
                glBindTexture(GL_TEXTURE_2D, g_rt_b2.tex);
                glUniform2f(g_loc_bl_off, 2.5f / (float)g_rt_b2.w, 2.5f / (float)g_rt_b2.h);
                draw_post_quad();
            } else {
                do_bloom = 0;
            }
        }

        if (do_gr) {
            int gw = rw / 2; if (gw < 64) gw = 64;
            int gh = rh / 2; if (gh < 64) gh = 64;
            if (!ensure_post_rt(&g_rt_gr, gw, gh)) {
                run_gr2d = 0; run_gr3d = 0; do_gr = 0;
            } else {
                if (run_gr2d && !ensure_post_rt(&g_rt_gr2, gw, gh)) {
                    run_gr2d = 0;
                }
                if (run_gr2d) {
                    /* Pass 0: anti-aliased sky occlusion + sun lobe -> g_rt_gr.r (clear .g=0) */
                    C_ORIG(BindFramebuffer, GL_FRAMEBUFFER, g_rt_gr.fbo);
                    if (g_sys_Viewport) g_sys_Viewport(0, 0, g_rt_gr.w, g_rt_gr.h);
                    else C_ORIG(Viewport, 0, 0, g_rt_gr.w, g_rt_gr.h);
                    glUseProgram(g_prog_gr_occ);
                    glActiveTexture(GL_TEXTURE0);
                    glBindTexture(GL_TEXTURE_2D, g_rt_scene.tex);
                    glUniform1i(g_loc_go_depth, 0);
                    glUniform4f(g_loc_go_proj, g_post_frustum.fx, g_post_frustum.fy,
                                g_post_frustum.cx, g_post_frustum.cy);
                    glUniform2f(g_loc_go_sunuv, sun_uv[0], sun_uv[1]);
                    glUniform2f(g_loc_go_texel, 1.0f / (float)g_rt_scene.w, 1.0f / (float)g_rt_scene.h);
                    glUniform4f(g_loc_go_opts, g_post_sc_rgb ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f);
                    draw_post_quad();

                    /* Pass A: 8-tap radial blur -> g_rt_gr2.r */
                    C_ORIG(BindFramebuffer, GL_FRAMEBUFFER, g_rt_gr2.fbo);
                    glUseProgram(g_prog_gr_rad);
                    glActiveTexture(GL_TEXTURE0);
                    glBindTexture(GL_TEXTURE_2D, g_rt_gr.tex);
                    glUniform1i(g_loc_grr_tex, 0);
                    glUniform2f(g_loc_grr_sunuv, sun_uv[0], sun_uv[1]);
                    glUniform2f(g_loc_grr_step, g_gr_2d_q, g_gr_2d_decay);
                    draw_post_quad();

                    /* Pass B: 8-tap hierarchical radial blur -> g_rt_gr.r (64 tap efektif) */
                    C_ORIG(BindFramebuffer, GL_FRAMEBUFFER, g_rt_gr.fbo);
                    glBindTexture(GL_TEXTURE_2D, g_rt_gr2.tex);
                    glUniform2f(g_loc_grr_step, pow8f_fast(g_gr_2d_q), pow8f_fast(g_gr_2d_decay));
                    draw_post_quad();
                }
                if (run_gr3d) {
                    C_ORIG(BindFramebuffer, GL_FRAMEBUFFER, g_rt_gr.fbo);
                    if (g_sys_Viewport) g_sys_Viewport(0, 0, g_rt_gr.w, g_rt_gr.h);
                    else C_ORIG(Viewport, 0, 0, g_rt_gr.w, g_rt_gr.h);
                    if (run_gr2d) glColorMask(GL_FALSE, GL_TRUE, GL_FALSE, GL_FALSE);
                    glUseProgram(g_prog_gr);
                    glActiveTexture(GL_TEXTURE0);
                    glBindTexture(GL_TEXTURE_2D, g_rt_scene.tex);
                    glActiveTexture(GL_TEXTURE1);
                    glBindTexture(GL_TEXTURE_2D, g_rt_sh_near.tex);
                    glActiveTexture(GL_TEXTURE2);
                    glBindTexture(GL_TEXTURE_2D, (g_post_use_far && g_rt_sh_far.tex) ? g_rt_sh_far.tex : g_rt_sh_near.tex);
                    glUniform1i(g_loc_gr_depth, 0);
                    glUniform1i(g_loc_gr_sh_near, 1);
                    glUniform1i(g_loc_gr_sh_far, 2);
                    if (g_sys_UniformMatrix4fv) {
                        g_sys_UniformMatrix4fv(g_loc_gr_to_near, 1, GL_FALSE, g_post_to_near);
                        g_sys_UniformMatrix4fv(g_loc_gr_to_far,  1, GL_FALSE, g_post_to_far);
                    } else {
                        glUniformMatrix4fv(g_loc_gr_to_near, 1, GL_FALSE, g_post_to_near);
                        glUniformMatrix4fv(g_loc_gr_to_far,  1, GL_FALSE, g_post_to_far);
                    }
                    glUniform4f(g_loc_gr_proj, g_post_frustum.fx, g_post_frustum.fy,
                                g_post_frustum.cx, g_post_frustum.cy);
                    glUniform2f(g_loc_gr_projz, g_post_frustum.p22, g_post_frustum.p23);
                    glUniform3f(g_loc_gr_sun, g_post_sun_v[0], g_post_sun_v[1], g_post_sun_v[2]);
                    glUniform4f(g_loc_gr_opts,
                                (g_post_use_far && g_rt_sh_far.tex) ? 1.0f : 0.0f,
                                0.0f,
                                g_post_sc_rgb ? 1.0f : 0.0f,
                                g_post_sh_rgb ? 1.0f : 0.0f);
                    glUniform4f(g_loc_gr_par, g_gr_max_dist, g_gr_scatter, g_gr_bias, 0.0f);
                    draw_post_quad();
                    if (run_gr2d) glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
                }
                do_gr = run_gr2d || run_gr3d;
            }
        }

        C_ORIG(BindFramebuffer, GL_FRAMEBUFFER, 0);
        if (g_sys_Viewport) g_sys_Viewport(0, 0, fw, fh);
        else C_ORIG(Viewport, 0, 0, fw, fh);
        glUseProgram(g_prog_post);
        glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, g_rt_3d.tex);
        glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, do_bloom ? g_rt_b0.tex : g_rt_3d.tex);
        glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D, do_bloom ? g_rt_b1.tex : g_rt_3d.tex);
        glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D, has_depth ? g_rt_scene.tex : g_rt_3d.tex);
        glActiveTexture(GL_TEXTURE4); glBindTexture(GL_TEXTURE_2D, do_gr ? g_rt_gr.tex : g_rt_3d.tex);
        glActiveTexture(GL_TEXTURE5); glBindTexture(GL_TEXTURE_2D, do_mask ? g_rt_refl_mask.tex : g_rt_3d.tex);
        glActiveTexture(GL_TEXTURE6); glBindTexture(GL_TEXTURE_2D, do_sh_gate ? g_rt_sh_near.tex : g_rt_3d.tex);

        glUniform1i(g_loc_p_sc, 0);
        glUniform1i(g_loc_p_bt, 1);
        glUniform1i(g_loc_p_bw, 2);
        glUniform1i(g_loc_p_sd, 3);
        glUniform1i(g_loc_p_gr, 4);
        glUniform1i(g_loc_p_rmask, 5);
        glUniform1i(g_loc_p_shn, 6);
        glUniform4f(g_loc_p_fx, do_bloom ? 1.0f : 0.0f, do_gr ? 1.0f : 0.0f,
                    do_sun ? 1.0f : 0.0f, do_refl ? 1.0f : 0.0f);
        float tw = gf_clamp(g_bloom_tight, 0.0f, 1.0f);
        glUniform4f(g_loc_p_bpar, g_bloom_str, tw, 1.0f - tw, g_post_tonemap ? 1.0f : 0.0f);
        glUniform4f(g_loc_p_grt, sr, sg, sb, run_gr2d ? (g_godrays_str * gr_w2d) : 0.0f);
        glUniform3f(g_loc_p_sund, g_post_sun_v[0], g_post_sun_v[1], g_post_sun_v[2]);
        glUniform4f(g_loc_p_sunm, g_sun_str, sun_vis,
                    has_depth ? (g_post_sc_rgb ? 1.0f : 0.0f) : -1.0f,
                    g_post_exposure);
        if (has_depth) {
            glUniform4f(g_loc_p_proj, g_post_frustum.fx, g_post_frustum.fy,
                        g_post_frustum.cx, g_post_frustum.cy);
            glUniform2f(g_loc_p_projz, g_post_frustum.p22, g_post_frustum.p23);
            glUniform2f(g_loc_p_sctex, 1.0f / (float)g_rt_scene.w, 1.0f / (float)g_rt_scene.h);
        } else {
            glUniform4f(g_loc_p_proj, 1.0f, 1.0f, 0.0f, 0.0f);
            glUniform2f(g_loc_p_projz, -1.0f, -1.0f);
            glUniform2f(g_loc_p_sctex, 1.0f / (float)rw, 1.0f / (float)rh);
        }
        glUniform2f(g_loc_p_grtex,
                    do_gr ? (1.0f / (float)g_rt_gr.w) : 0.0f,
                    do_gr ? (1.0f / (float)g_rt_gr.h) : 0.0f);
        glUniform4f(g_loc_p_rpar, g_refl_str, g_refl_spec, g_refl_gloss, g_refl_ssr ? 1.0f : 0.0f);
        float hr = g_fog_on ? g_fog_r : 0.68f;
        float hg = g_fog_on ? g_fog_g : 0.77f;
        float hb = g_fog_on ? g_fog_b : 0.88f;
        glUniform4f(g_loc_p_rfog, hr, hg, hb,
                    g_fog_on ? gf_min(g_refl_dist, g_fog_end) : g_refl_dist);
        if (g_sys_UniformMatrix4fv) g_sys_UniformMatrix4fv(g_loc_p_ton, 1, GL_FALSE, g_post_to_near);
        else glUniformMatrix4fv(g_loc_p_ton, 1, GL_FALSE, g_post_to_near);
        glUniform4f(g_loc_p_rextra, do_mask ? 1.0f : 0.0f, do_sh_gate ? 1.0f : 0.0f,
                    g_post_sh_rgb ? 1.0f : 0.0f, run_gr3d ? (g_gr_3d_str * gr_w3d) : 0.0f);
        draw_post_quad();
    } else if (ensure_blit3d_prog()) {
        C_ORIG(BindFramebuffer, GL_FRAMEBUFFER, 0);
        if (g_sys_Viewport) g_sys_Viewport(0, 0, fw, fh);
        else C_ORIG(Viewport, 0, 0, fw, fh);
        static const float q[8] = { -1.f, -1.f, 1.f, -1.f, -1.f, 1.f, 1.f, 1.f };
        glUseProgram(g_prog_blit3d);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, g_rt_3d.tex);
        glUniform1i(g_loc_b3d_tex, 0);
        for (int i = 1; i < MAX_SAVED_AT; i++) glDisableVertexAttribArray((GLuint)i);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, q);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    }
    restore_gl_state(&sv);
    glActiveTexture(GL_TEXTURE4);
    glBindTexture(GL_TEXTURE_2D, (GLuint)prev_tex4);
    glActiveTexture((GLenum)sv.act_tex);

    C_ORIG(BindFramebuffer, GL_FRAMEBUFFER, 0);
    if (g_sys_Viewport) g_sys_Viewport(0, 0, fw, fh);
    else C_ORIG(Viewport, 0, 0, fw, fh);
    if (sv.sc_on && rw > 0 && rh > 0) {
        int sx = (int)((long long)sv.sc_box[0] * fw / rw);
        int sy = (int)((long long)sv.sc_box[1] * fh / rh);
        int sw = (int)((long long)sv.sc_box[2] * fw / rw);
        int sh = (int)((long long)sv.sc_box[3] * fh / rh);
        C_ORIG(Scissor, sx, sy, sw, sh);
    }
    g_rt_3d_active = 0;
    g_game_cur_fbo = 0;
    g_in_pass = 0;
    if (g_frame_no == 5 || g_frame_no == 30 || (g_frame_no % 180) == 0) {
        char bm[224];
        snprintf(bm, sizeof(bm),
                 "v3-r3d blit tag=%s %dx%d->%dx%d post=%.2fms bl=%d gr=%d(2d=%d 3d=%d w2=%.2f) sun=%d refl=%d(rm=%d msk=%d ssr=%d) suv=(%.2f,%.2f) vis=%.2f",
                 tag, rw, rh, fw, fh, now_ms() - pt0, do_bloom, do_gr, run_gr2d, run_gr3d, gr_w2d, do_sun, do_refl,
                 g_refl_mask_draws, do_mask, g_refl_ssr, sun_uv[0], sun_uv[1], sun_vis);
        glog(bm);
    }
}

static void begin_new_frame_state(void) {
    if (g_rec_cnt > 0 || g_world_draws > 0 || g_3d_draws_est > 0 || g_empty_begins >= 2) {
        g_last_world_draws = g_world_draws;
        g_last_3d_draws = g_3d_draws_est;
        g_empty_begins = 0;
    } else {
        g_empty_begins++;
    }
    g_rec_cnt = 0;
    g_world_draws = 0;
    g_3d_draws_est = 0;
    g_frame_composited = 0;
    g_scene_vp_valid = 0;
    g_frame_no++;
    apply_pending_ui();
    if (!g_ui_override && g_frame_no - g_cfg_chk_frame >= 90) {
        g_cfg_chk_frame = g_frame_no;
        load_cfg();
    }
}

/* ---------- Program reflection (read-only uniforms & attributes) ---------- */

static int score_light_name(const char *nm) {
    if (strcmp(nm, "mainLightDir") == 0) return 100;
    if (ci_has(nm, "mainlightdir")) return 90;
    if (ci_has(nm, "spot") || ci_has(nm, "headlight") || ci_has(nm, "point") ||
        ci_has(nm, "color") || ci_has(nm, "ambient") || ci_has(nm, "pos")) return 0;
    if (ci_has(nm, "sundir") || ci_eq(nm, "u_sun") || ci_has(nm, "sun_dir")) return 70;
    if (ci_has(nm, "lightdir") || ci_has(nm, "light_dir")) return 60;
    return 0;
}

static int is_mvp_name(const char *nm) {
    return ci_eq(nm, "uMVP") || ci_eq(nm, "mvp") || ci_eq(nm, "matMVP") ||
           ci_has(nm, "worldviewproj") || ci_has(nm, "modelviewproj") ||
           ci_eq(nm, "uWVP") || ci_eq(nm, "wvp") || ci_eq(nm, "u_mvp");
}

static void reflect_program(struct ProgRec *pr) {
    if (!pr || !pr->id) return;
    pr->linked = 1;
    pr->attr_pos = -1;
    pr->attr_uv = -1;
    pr->loc_mvp = -1;
    pr->loc_model = -1;
    pr->loc_vp = -1;
    pr->loc_mv = -1;
    pr->loc_proj = -1;
    pr->auto_mvp_loc = -1;
    pr->loc_main_light = -1;
    pr->light_prio = 0;
    pr->loc_diff = -1;
    pr->diff_unit = 0;
    pr->has_mvp = 0;
    pr->has_model = 0;
    pr->has_vp = 0;
    pr->has_mv = 0;
    pr->has_proj = 0;
    pr->has_raw_light = 0;
    pr->refl_kind = REFL_KIND_NONE;
    pr->refl_logged = 0;

    struct ShaderRec *vs = shader_slot(pr->vs_id, 0);
    struct ShaderRec *fs = shader_slot(pr->fs_id, 0);
    pr->is_ui = (vs && vs->is_ui) || (fs && fs->is_ui);
    pr->is_sky = (vs && vs->is_sky) || (fs && fs->is_sky);
    pr->light_neg = (vs && vs->light_neg) || (fs && fs->light_neg);
    pr->is_skinned = (vs && vs->has_skin_src);
    if (vs) strncpy(pr->vs_name, vs->name, 63);
    if (fs) strncpy(pr->fs_name, fs->name, 63);

    GLint nat = 0, max_al = 0;
    glGetProgramiv(pr->id, GL_ACTIVE_ATTRIBUTES, &nat);
    glGetProgramiv(pr->id, GL_ACTIVE_ATTRIBUTE_MAX_LENGTH, &max_al);
    if (max_al < 64) max_al = 64;
    char *abuf = (char *)malloc((size_t)max_al);
    if (abuf) {
        int best_pos_score = 0, best_uv_score = 0;
        for (GLint i = 0; i < nat; i++) {
            GLsizei len = 0; GLint sz = 0; GLenum ty = 0;
            glGetActiveAttrib(pr->id, (GLuint)i, max_al, &len, &sz, &ty, abuf);
            GLint loc = glGetAttribLocation(pr->id, abuf);
            if (loc < 0) continue;

            if (ci_has(abuf, "bone") || ci_has(abuf, "blendweight") || ci_has(abuf, "blendind") ||
                ci_has(abuf, "joint") || ci_has(abuf, "skinweight")) {
                pr->is_skinned = 1;
            }
            if (ty == GL_FLOAT_VEC3 || ty == GL_FLOAT_VEC4) {
                int sc = 0;
                if (ci_eq(abuf, "position") || ci_eq(abuf, "aPosition") || ci_eq(abuf, "inPosition") ||
                    ci_eq(abuf, "aPos") || ci_eq(abuf, "vPos")) sc = 100;
                else if (ci_has(abuf, "position") || ci_has(abuf, "pos")) sc = 70;
                else if (ci_has(abuf, "vertex") && !ci_has(abuf, "color") && !ci_has(abuf, "norm")) sc = 60;
                if (sc > best_pos_score) { best_pos_score = sc; pr->attr_pos = loc; }
            }
            if (ty == GL_FLOAT_VEC2 || ty == GL_FLOAT_VEC4) {
                int sc = 0;
                if (ci_eq(abuf, "texcoord0") || ci_eq(abuf, "aTexCoord") || ci_eq(abuf, "uv0") ||
                    ci_eq(abuf, "aUV") || ci_eq(abuf, "texCoord")) sc = 100;
                else if (ci_has(abuf, "texcoord") || ci_has(abuf, "uv") || ci_has(abuf, "tc0")) sc = 70;
                if (sc > best_uv_score) { best_uv_score = sc; pr->attr_uv = loc; }
            }
        }
        free(abuf);
    }

    GLint nu = 0, max_ul = 0;
    glGetProgramiv(pr->id, GL_ACTIVE_UNIFORMS, &nu);
    glGetProgramiv(pr->id, GL_ACTIVE_UNIFORM_MAX_LENGTH, &max_ul);
    if (max_ul < 64) max_ul = 64;
    char *ubuf = (char *)malloc((size_t)max_ul);
    if (ubuf) {
        int best_diff_score = 0;
        for (GLint i = 0; i < nu; i++) {
            GLsizei len = 0; GLint sz = 0; GLenum ty = 0;
            glGetActiveUniform(pr->id, (GLuint)i, max_ul, &len, &sz, &ty, ubuf);
            GLint loc = glGetUniformLocation(pr->id, ubuf);
            if (loc < 0) continue;

            if (ty == GL_FLOAT_MAT4) {
                if (sz > 1 && (ci_has(ubuf, "bone") || ci_has(ubuf, "skin") ||
                               ci_has(ubuf, "palette") || ci_has(ubuf, "joint"))) {
                    pr->is_skinned = 1;
                } else if (is_mvp_name(ubuf)) {
                    pr->loc_mvp = loc;
                } else if (ci_eq(ubuf, "viewProj") || ci_eq(ubuf, "matViewProj") ||
                           ci_eq(ubuf, "uViewProj") || ci_eq(ubuf, "uVP")) {
                    pr->loc_vp = loc;
                } else if (ci_eq(ubuf, "modelView") || ci_eq(ubuf, "matModelView") ||
                           ci_eq(ubuf, "uModelView") || ci_eq(ubuf, "uMV")) {
                    pr->loc_mv = loc;
                } else if (ci_eq(ubuf, "world") || ci_eq(ubuf, "model") ||
                           ci_eq(ubuf, "uModel") || ci_eq(ubuf, "matWorld")) {
                    pr->loc_model = loc;
                } else if (ci_eq(ubuf, "proj") || ci_eq(ubuf, "projection") ||
                           ci_eq(ubuf, "uProj") || ci_eq(ubuf, "uProjection")) {
                    pr->loc_proj = loc;
                }
            } else if (ty == GL_FLOAT_VEC3 || ty == GL_FLOAT_VEC4) {
                int prio = score_light_name(ubuf);
                if (prio > pr->light_prio) {
                    pr->light_prio = prio;
                    pr->loc_main_light = loc;
                }
            } else if (ty == GL_SAMPLER_2D) {
                int sc = 0;
                if (ci_has(ubuf, "diffuse") || ci_has(ubuf, "albedo") || ci_eq(ubuf, "tex0") ||
                    ci_eq(ubuf, "s_diffuse") || ci_eq(ubuf, "uTex") || ci_eq(ubuf, "mainTex")) sc = 90;
                else if (ci_has(ubuf, "tex") && !ci_has(ubuf, "norm") && !ci_has(ubuf, "bump") &&
                         !ci_has(ubuf, "spec") && !ci_has(ubuf, "env") && !ci_has(ubuf, "shadow")) sc = 50;
                if (sc > best_diff_score) {
                    best_diff_score = sc;
                    pr->loc_diff = loc;
                }
            }
        }
        free(ubuf);
    }

    if (!pr->is_ui && !pr->is_sky) {
        if (fs && fs->refl_kind > REFL_KIND_NONE) pr->refl_kind = fs->refl_kind;
        else if (vs && vs->refl_kind > REFL_KIND_NONE) pr->refl_kind = vs->refl_kind;
    }
    if (pr->is_ui) pr->role = ROLE_IGNORE;
    else if (pr->is_sky) pr->role = ROLE_SKY;
    else if (pr->is_skinned) pr->role = ROLE_WORLD_SKIN;
    else if (fs && (fs->is_alpha || fs->has_discard)) pr->role = ROLE_ALPHA;
    else if ((vs && vs->is_world) || (fs && fs->is_world)) pr->role = ROLE_WORLD;
    else pr->role = ROLE_UNKNOWN;
}

/* ---------- Draw recording & pre-HUD trigger ---------- */

static void record_draw(int is_indexed, GLenum mode, GLsizei count,
                        GLenum idx_type, GLint first, const void *indices) {
    if (g_rt_3d_active && !g_in_pass && g_cur_prog && count > 0) {
        struct ProgRec *upr = prog_slot(g_cur_prog, 0);
        if (upr && upr->linked) {
            if (upr->role == ROLE_IGNORE || upr->is_ui) {
                if (g_cfg_enabled && (g_shadow_mode > 0 || need_post_depth()) && !g_frame_composited && g_world_draws >= 3)
                    run_deferred_shadow_composite("ui");
                resolve_3d_fbo("ui");
                return;
            }
            if (upr->role != ROLE_SKY) g_3d_draws_est++;
        }
    } else if (!g_in_pass && g_cur_prog && count > 0 && (g_res_scale < 100 || need_post_fx())) {
        struct ProgRec *upr = prog_slot(g_cur_prog, 0);
        if (upr && upr->linked && upr->role != ROLE_IGNORE && !upr->is_ui && upr->role != ROLE_SKY &&
            g_vp_w >= 400 && g_vp_h >= 240) g_3d_draws_est++;
    }
    if (!g_cfg_enabled || (g_shadow_mode <= 0 && !need_post_depth()) || g_in_pass || g_frame_composited) return;
    if (!g_cur_prog || count <= 0) return;

    struct ProgRec *pr = prog_slot(g_cur_prog, 0);
    if (!pr || !pr->linked) return;

    if (pr->role == ROLE_IGNORE || pr->is_ui) {
        if (g_world_draws >= 3) run_deferred_shadow_composite("ui");
        if (g_rt_3d_active) resolve_3d_fbo("ui");
        return;
    }
    if (pr->role == ROLE_SKY) return;

    if (mode != GL_TRIANGLES && mode != GL_TRIANGLE_STRIP && mode != GL_TRIANGLE_FAN) return;
    if (g_vp_w < 400 || g_vp_h < 240) return;
    if (g_max_vp_w >= 400 && g_vp_w * 4 < g_max_vp_w * 3) return;

    float mvp[16];
    int got_mvp = 0;
    if (pr->has_mvp) {
        memcpy(mvp, pr->last_mvp, sizeof(mvp));
        got_mvp = 1;
    } else if (pr->has_vp && pr->has_model) {
        mat4_mul(pr->last_vp, pr->last_model, mvp);
        got_mvp = 1;
    } else if (pr->has_proj && pr->has_mv) {
        mat4_mul(pr->last_proj, pr->last_mv, mvp);
        got_mvp = 1;
    }
    if (!got_mvp) return;

    if (is_ortho_matrix(mvp)) {
        if (g_world_draws >= 3) run_deferred_shadow_composite("ui");
        if (g_rt_3d_active) resolve_3d_fbo("ortho");
        return;
    }

    if (!extract_frustum_from_mvp(mvp, NULL, 0)) return;
    if (g_rec_cnt >= REC_CAP) return;

    GLint pos_loc = pr->attr_pos;
    if (pos_loc < 0 || pos_loc >= MAX_ATTR || !g_attr[pos_loc].enabled) {
        if (g_attr[0].enabled && (g_attr[0].size == 3 || g_attr[0].size == 4) && g_attr[0].type == GL_FLOAT) {
            pos_loc = 0;
        } else {
            return;
        }
    }

    if (!g_scene_vp_valid) {
        g_scene_vp[0] = g_vp_x; g_scene_vp[1] = g_vp_y;
        g_scene_vp[2] = g_vp_w; g_scene_vp[3] = g_vp_h;
        g_scene_vp_valid = 1;
    }

    struct DrawRec *dr = &g_rec[g_rec_cnt++];
    dr->valid = 1;
    dr->prog = pr->id;
    dr->role = (pr->role == ROLE_UNKNOWN) ? ROLE_WORLD : pr->role;
    dr->is_indexed = is_indexed;
    dr->mode = mode;
    dr->count = count;
    dr->idx_type = idx_type;
    dr->first = first;
    dr->indices = indices;
    dr->ebo = is_indexed ? g_cur_ebo : 0;
    dr->pos = g_attr[pos_loc];
    dr->has_uv = 0;
    dr->diff_tex = 0;
    if (pr->attr_uv >= 0 && pr->attr_uv < MAX_ATTR && g_attr[pr->attr_uv].enabled) {
        dr->uv = g_attr[pr->attr_uv];
        dr->has_uv = 1;
        if (pr->diff_unit >= 0 && pr->diff_unit < 8) {
            dr->diff_tex = g_bound_tex[pr->diff_unit];
        }
    }
    memcpy(dr->raw_mvp, mvp, sizeof(mvp));
    dr->blend_on = g_blend;
    dr->depth_mask = g_depth_mask;
    dr->refl_kind = pr->refl_kind;
#if DUMP_REFL_SHADERS
    if (!pr->refl_logged) {
        struct ShaderRec *vs = shader_slot(pr->vs_id, 0);
        struct ShaderRec *fs = shader_slot(pr->fs_id, 0);
        char rmsg[256];
        snprintf(rmsg, sizeof(rmsg),
                 "refl-draw p=%u rk=%d role=%d vs=%s fs=%s bl=%d dm=%d cube=%d rkw=%d disc=%d",
                 (unsigned)pr->id, pr->refl_kind, (int)dr->role,
                 pr->vs_name[0] ? pr->vs_name : "-",
                 pr->fs_name[0] ? pr->fs_name : "-",
                 dr->blend_on, dr->depth_mask,
                 ((vs && vs->has_cube) || (fs && fs->has_cube)) ? 1 : 0,
                 ((vs && vs->has_refl_kw) || (fs && fs->has_refl_kw)) ? 1 : 0,
                 (fs && fs->has_discard) ? 1 : 0);
        refl_dump_log(rmsg);
        pr->refl_logged = 1;
    }
#endif
    dr->has_light = pr->has_raw_light;
    if (dr->has_light) {
        memcpy(dr->raw_light, pr->raw_light, sizeof(dr->raw_light));
        dr->light_neg = pr->light_neg;
    }
    g_world_draws++;
}

static void invalidate_buf(GLuint buf) {
    if (!buf) return;
    for (int i = 0; i < g_rec_cnt; i++) {
        if (g_rec[i].valid && (g_rec[i].pos.vbo == buf || g_rec[i].ebo == buf ||
                               (g_rec[i].has_uv && g_rec[i].uv.vbo == buf))) {
            g_rec[i].valid = 0;
        }
    }
}

/* ---------- Anisotropic filtering ---------- */

static void init_aniso_once(void) {
    if (g_af_inited) return;
    const char *ext = (const char *)glGetString(GL_EXTENSIONS);
    if (!ext) return;
    g_af_inited = 1;
    if (g_aniso > 1 && strstr(ext, "GL_EXT_texture_filter_anisotropic")) {
        GLfloat max_a = 1.0f;
        glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT, &max_a);
        g_af_eff = gf_clamp((float)g_aniso, 1.0f, (float)max_a);
        g_af_ok = (g_af_eff > 1.05f);
        char msg[96];
        snprintf(msg, sizeof(msg), "aniso-init ok=%d max=%.1f use=%.1f", g_af_ok, (float)max_a, g_af_eff);
        glog(msg);
    }
}

static int is_internal_tex(GLuint tex) {
    return tex != 0 && (tex == g_rt_scene.tex || tex == g_rt_sh_near.tex ||
                        tex == g_rt_sh_far.tex || tex == g_rt_3d.tex ||
                        tex == g_rt_b0.tex || tex == g_rt_b1.tex ||
                        tex == g_rt_b2.tex || tex == g_rt_gr.tex || tex == g_rt_gr2.tex ||
                        tex == g_rt_refl_mask.tex);
}

/* ---------- Hooks ---------- */

#define HP_SLOTS 64
struct HpOrig { GLuint shader; char *src; };
static struct HpOrig g_hp_orig[HP_SLOTS];
static int g_hp_patched_cnt = 0;
static int g_fs_highp_ok = -1;

static int check_fs_highp(void) {
    if (g_fs_highp_ok < 0) {
        if (eglGetCurrentContext() == EGL_NO_CONTEXT) return 0;
        GLint range[2] = { 0, 0 }, prec = 0;
        glGetShaderPrecisionFormat(GL_FRAGMENT_SHADER, GL_HIGH_FLOAT, range, &prec);
        g_fs_highp_ok = (prec > 0) ? 1 : 0;
    }
    return g_fs_highp_ok;
}

static void hp_clear(GLuint sh) {
    for (int i = 0; i < HP_SLOTS; i++) {
        if (g_hp_orig[i].shader == sh) {
            free(g_hp_orig[i].src);
            g_hp_orig[i].src = NULL;
            g_hp_orig[i].shader = 0;
            return;
        }
    }
}

static int hp_save(GLuint sh, const char *orig, size_t len) {
    hp_clear(sh);
    for (int i = 0; i < HP_SLOTS; i++) {
        if (g_hp_orig[i].shader == 0) {
            char *copy = (char *)malloc(len + 1);
            if (!copy) return 0;
            memcpy(copy, orig, len);
            copy[len] = '\0';
            g_hp_orig[i].shader = sh;
            g_hp_orig[i].src = copy;
            return 1;
        }
    }
    return 0;
}

static char *hp_take(GLuint sh) {
    for (int i = 0; i < HP_SLOTS; i++) {
        if (g_hp_orig[i].shader == sh) {
            char *ptr = g_hp_orig[i].src;
            g_hp_orig[i].src = NULL;
            g_hp_orig[i].shader = 0;
            return ptr;
        }
    }
    return NULL;
}

static char *hp_replace_all(const char *src, const char *old_s, const char *new_s, int *chg) {
    size_t old_l = strlen(old_s), new_l = strlen(new_s), hits = 0;
    const char *p = src;
    while ((p = strstr(p, old_s)) != NULL) { hits++; p += old_l; }
    if (!hits) return NULL;
    size_t out_sz = strlen(src) + 1;
    if (new_l > old_l) out_sz += hits * (new_l - old_l);
    char *out = (char *)malloc(out_sz);
    if (!out) return NULL;
    const char *cur = src;
    char *dst = out;
    while ((p = strstr(cur, old_s)) != NULL) {
        size_t chunk = (size_t)(p - cur);
        memcpy(dst, cur, chunk); dst += chunk;
        memcpy(dst, new_s, new_l); dst += new_l;
        cur = p + old_l;
    }
    memcpy(dst, cur, strlen(cur) + 1);
    *chg += (int)hits;
    return out;
}

static char *hp_upgrade_uv(const char *src, int *chg) {
    static const char *const pairs[][2] = {
        { "varying mediump vec2 fp_texture", "varying highp vec2 fp_texture" },
        { "attribute mediump vec2 texture",  "attribute highp vec2 texture" },
        { "attribute mediump vec3 texture",  "attribute highp vec3 texture" },
    };
    *chg = 0;
    char *cur = NULL;
    for (size_t i = 0; i < sizeof(pairs) / sizeof(pairs[0]); i++) {
        char *nxt = hp_replace_all(cur ? cur : src, pairs[i][0], pairs[i][1], chg);
        if (nxt) { free(cur); cur = nxt; }
    }
    return cur;
}

static void hook_ShaderSource(GLuint shader, GLsizei count,
                              const GLchar *const *string, const GLint *length) {
    char *patched = NULL;
    if (!g_in_pass) hp_clear(shader);
    if (!g_in_pass && count > 0 && string) {
        size_t total = 0;
        int truncated = 0;
        for (GLsizei i = 0; i < count; i++) {
            if (!string[i]) continue;
            size_t part = (length && length[i] >= 0) ? (size_t)length[i] : strlen(string[i]);
            if (total + part > MAX_SH_BYTES) { total = MAX_SH_BYTES; truncated = 1; break; }
            total += part;
        }
        if (total > 0) {
            char *buf = (char *)malloc(total + 1);
            if (buf) {
                size_t off = 0;
                for (GLsizei i = 0; i < count && off < total; i++) {
                    if (!string[i]) continue;
                    size_t part = (length && length[i] >= 0) ? (size_t)length[i] : strlen(string[i]);
                    if (off + part > total) part = total - off;
                    memcpy(buf + off, string[i], part);
                    off += part;
                }
                buf[off] = '\0';

                struct ShaderRec *sr = shader_slot(shader, 1);
                if (sr) {
                    extract_shader_name(buf, sr->name);
                    sr->is_ui = is_ui_shader(sr->name, buf);
                    sr->is_world = is_world_vs(sr->name) || is_world_fs(sr->name);
                    sr->is_alpha = (strcmp(sr->name, "alphatest.fsh") == 0);
                    sr->has_discard = (strstr(buf, "discard") != NULL);
                    sr->is_sky = (!sr->is_ui && !sr->is_world &&
                                  (ci_has(sr->name, "sky") || ci_has(sr->name, "cloud") ||
                                   ci_has(sr->name, "skydome") || ci_has(sr->name, "skybox")));
                    sr->has_skin_src = (ci_has(buf, "boneMat") || ci_has(buf, "uBones") ||
                                        ci_has(buf, "skinMat") || ci_has(buf, "blendWeight"));
                    sr->light_neg = detect_negated_light_expr(buf);
                    sr->has_cube = (strstr(buf, "samplerCube") != NULL || strstr(buf, "textureCube") != NULL);
                    sr->has_refl_kw = (strstr(buf, "reflect(") != NULL || ci_has(buf, "fresnel") ||
                                       ci_has(buf, "envMap") || ci_has(buf, "uEnv"));
                    sr->refl_kind = refl_classify_shader(sr->name, sr->is_ui, sr->is_sky, sr->has_cube);
                    dump_shader_ro(shader, sr->name, buf, off);
#if DUMP_REFL_SHADERS
                    if (!sr->is_ui && !sr->is_sky) {
                        dump_refl_shader_ro(shader, sr->name, buf, off);
                    }
#endif
                }
                if (g_cfg_enabled && g_highp_uv && !truncated && strlen(buf) == off &&
                    (!sr || !sr->is_ui) && check_fs_highp()) {
                    int chg = 0;
                    char *cand = hp_upgrade_uv(buf, &chg);
                    if (cand && chg > 0 && hp_save(shader, buf, off)) {
                        patched = cand;
                        if (++g_hp_patched_cnt <= 8) {
                            char msg[160];
                            snprintf(msg, sizeof(msg), "highp-uv sh=%u name=%s chg=%d",
                                     shader, sr ? sr->name : "?", chg);
                            glog(msg);
                        }
                    } else {
                        free(cand);
                    }
                }
                free(buf);
            }
        }
    }
    if (patched) {
        const GLchar *const src[1] = { patched };
        C_ORIG(ShaderSource, shader, 1, src, NULL);
        free(patched);
        return;
    }
    C_ORIG(ShaderSource, shader, count, string, length);
}

static void hook_CompileShader(GLuint shader) {
    C_ORIG(CompileShader, shader);
    if (!g_in_pass) {
        char *orig = hp_take(shader);
        if (orig) {
            GLint ok = 0;
            glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
            if (!ok) {
                const GLchar *const src[1] = { orig };
                C_ORIG(ShaderSource, shader, 1, src, NULL);
                C_ORIG(CompileShader, shader);
                char msg[96];
                snprintf(msg, sizeof(msg), "highp-uv fallback sh=%u", shader);
                glog(msg);
            }
            free(orig);
        }
    }
}

static void hook_AttachShader(GLuint program, GLuint shader) {
    if (!g_in_pass) {
        struct ProgRec *pr = prog_slot(program, 1);
        if (pr) {
            GLint stype = 0;
            glGetShaderiv(shader, GL_SHADER_TYPE, &stype);
            if (stype == GL_VERTEX_SHADER) pr->vs_id = shader;
            else if (stype == GL_FRAGMENT_SHADER) pr->fs_id = shader;
        }
    }
    C_ORIG(AttachShader, program, shader);
}

static void hook_LinkProgram(GLuint program) {
    C_ORIG(LinkProgram, program);
    if (!g_in_pass) {
        GLint ok = 0;
        glGetProgramiv(program, GL_LINK_STATUS, &ok);
        if (ok) {
            struct ProgRec *pr = prog_slot(program, 1);
            if (pr) reflect_program(pr);
        }
    }
}

static void hook_UseProgram(GLuint program) {
    C_ORIG(UseProgram, program);
    if (!g_in_pass) {
        g_cur_prog = program;
        if (program) {
            struct ProgRec *pr = prog_slot(program, 1);
            if (pr && !pr->linked) reflect_program(pr);
        }
    }
}

static void hook_DeleteShader(GLuint shader) {
    if (!g_in_pass) {
        hp_clear(shader);
        struct ShaderRec *sr = shader_slot(shader, 0);
        if (sr) memset(sr, 0, sizeof(*sr));
    }
    C_ORIG(DeleteShader, shader);
}

static void hook_DeleteProgram(GLuint program) {
    if (!g_in_pass) {
        struct ProgRec *pr = prog_slot(program, 0);
        if (pr) memset(pr, 0, sizeof(*pr));
        if (g_cur_prog == program) g_cur_prog = 0;
    }
    C_ORIG(DeleteProgram, program);
}

static int apply_far_clip(float m[16]) {
    if (g_far_clip <= 0.0f) return 0;
    struct FrustumP f;
    if (!extract_frustum_from_mvp(m, &f, 0)) return 0;
    if (f.far_z <= g_far_clip + 1.0f) return 0;
    if (g_far_clip <= f.near_z * 8.0f) return 0;

    float n = f.near_z;
    float fc = g_far_clip;
    float p22_new = -(fc + n) / (fc - n);
    float p23_new = -(2.0f * fc * n) / (fc - n);

    m[2]  = -p22_new * m[3];
    m[6]  = -p22_new * m[7];
    m[10] = -p22_new * m[11];
    m[14] = -p22_new * m[15] + p23_new;
    return 1;
}

static void hook_UniformMatrix4fv(GLint loc, GLsizei count, GLboolean transpose, const GLfloat *val) {
    if (g_in_pass || !g_cfg_enabled || !val || count != 1 || !g_cur_prog) {
        C_ORIG(UniformMatrix4fv, loc, count, transpose, val);
        return;
    }

    struct ProgRec *pr = prog_slot(g_cur_prog, 0);
    if (!pr || pr->role == ROLE_IGNORE || pr->role == ROLE_SKY) {
        C_ORIG(UniformMatrix4fv, loc, count, transpose, val);
        return;
    }

    float m[16];
    if (transpose) mat4_transpose(val, m);
    else memcpy(m, val, sizeof(m));

    int patched = 0;
    if (loc == pr->loc_mvp && pr->loc_mvp >= 0) {
        patched = apply_far_clip(m);
        memcpy(pr->last_mvp, m, sizeof(m));
        pr->has_mvp = 1;
    } else if (loc == pr->loc_model && pr->loc_model >= 0) {
        memcpy(pr->last_model, m, sizeof(m));
        pr->has_model = 1;
    } else if (loc == pr->loc_vp && pr->loc_vp >= 0) {
        patched = apply_far_clip(m);
        memcpy(pr->last_vp, m, sizeof(m));
        pr->has_vp = 1;
    } else if (loc == pr->loc_mv && pr->loc_mv >= 0) {
        memcpy(pr->last_mv, m, sizeof(m));
        pr->has_mv = 1;
    } else if (loc == pr->loc_proj && pr->loc_proj >= 0) {
        patched = apply_far_clip(m);
        memcpy(pr->last_proj, m, sizeof(m));
        pr->has_proj = 1;
    } else if (pr->loc_mvp < 0 && !pr->has_vp && !pr->has_proj) {
        if (pr->auto_mvp_loc == loc || extract_frustum_from_mvp(m, NULL, 0)) {
            pr->auto_mvp_loc = loc;
            patched = apply_far_clip(m);
            memcpy(pr->last_mvp, m, sizeof(m));
            pr->has_mvp = 1;
        }
    }

    if (patched) C_ORIG(UniformMatrix4fv, loc, count, GL_FALSE, m);
    else C_ORIG(UniformMatrix4fv, loc, count, transpose, val);
}

static void record_light_vec(GLint loc, float x, float y, float z) {
    if (!g_cur_prog) return;
    struct ProgRec *pr = prog_slot(g_cur_prog, 0);
    if (!pr || pr->loc_main_light < 0 || loc != pr->loc_main_light) return;
    if (x * x + y * y + z * z >= 1e-4f) {
        pr->raw_light[0] = x;
        pr->raw_light[1] = y;
        pr->raw_light[2] = z;
        pr->has_raw_light = 1;
    }
}

static void hook_Uniform3fv(GLint loc, GLsizei count, const GLfloat *val) {
    C_ORIG(Uniform3fv, loc, count, val);
    if (!g_in_pass && g_cfg_enabled && val && count == 1) record_light_vec(loc, val[0], val[1], val[2]);
}

static void hook_Uniform3f(GLint loc, GLfloat x, GLfloat y, GLfloat z) {
    C_ORIG(Uniform3f, loc, x, y, z);
    if (!g_in_pass && g_cfg_enabled) record_light_vec(loc, x, y, z);
}

static void hook_Uniform4fv(GLint loc, GLsizei count, const GLfloat *val) {
    C_ORIG(Uniform4fv, loc, count, val);
    if (!g_in_pass && g_cfg_enabled && val && count == 1) record_light_vec(loc, val[0], val[1], val[2]);
}

static void hook_Uniform4f(GLint loc, GLfloat x, GLfloat y, GLfloat z, GLfloat w) {
    C_ORIG(Uniform4f, loc, x, y, z, w);
    if (!g_in_pass && g_cfg_enabled) record_light_vec(loc, x, y, z);
}

static void hook_Uniform1i(GLint loc, GLint v) {
    C_ORIG(Uniform1i, loc, v);
    if (!g_in_pass && g_cur_prog && v >= 0 && v < 8) {
        struct ProgRec *pr = prog_slot(g_cur_prog, 0);
        if (pr && pr->loc_diff >= 0 && loc == pr->loc_diff) pr->diff_unit = v;
    }
}

static void hook_Uniform1f(GLint loc, GLfloat v) {
    C_ORIG(Uniform1f, loc, v);
}

static void hook_VertexAttribPointer(GLuint idx, GLint sz, GLenum ty, GLboolean nm,
                                     GLsizei st, const void *ptr) {
    C_ORIG(VertexAttribPointer, idx, sz, ty, nm, st, ptr);
    if (!g_in_pass && idx < MAX_ATTR) {
        g_attr[idx].vbo = g_cur_vbo;
        g_attr[idx].size = sz;
        g_attr[idx].type = ty;
        g_attr[idx].norm = nm;
        g_attr[idx].stride = st;
        g_attr[idx].ptr = ptr;
    }
}

static void hook_EnableVertexAttribArray(GLuint idx) {
    C_ORIG(EnableVertexAttribArray, idx);
    if (!g_in_pass && idx < MAX_ATTR) g_attr[idx].enabled = 1;
}

static void hook_DisableVertexAttribArray(GLuint idx) {
    C_ORIG(DisableVertexAttribArray, idx);
    if (!g_in_pass && idx < MAX_ATTR) g_attr[idx].enabled = 0;
}

static void hook_BindBuffer(GLenum target, GLuint buf) {
    C_ORIG(BindBuffer, target, buf);
    if (!g_in_pass) {
        if (target == GL_ARRAY_BUFFER) g_cur_vbo = buf;
        else if (target == GL_ELEMENT_ARRAY_BUFFER) g_cur_ebo = buf;
    }
}

static void hook_BufferData(GLenum target, GLsizeiptr size, const void *data, GLenum usage) {
    C_ORIG(BufferData, target, size, data, usage);
    if (!g_in_pass) {
        if (target == GL_ARRAY_BUFFER) invalidate_buf(g_cur_vbo);
        else if (target == GL_ELEMENT_ARRAY_BUFFER) invalidate_buf(g_cur_ebo);
    }
}

static void hook_BufferSubData(GLenum target, GLintptr offset, GLsizeiptr size, const void *data) {
    C_ORIG(BufferSubData, target, offset, size, data);
    if (!g_in_pass) {
        if (target == GL_ARRAY_BUFFER) invalidate_buf(g_cur_vbo);
        else if (target == GL_ELEMENT_ARRAY_BUFFER) invalidate_buf(g_cur_ebo);
    }
}

static void hook_DeleteBuffers(GLsizei n, const GLuint *bufs) {
    if (!g_in_pass && bufs) {
        for (GLsizei i = 0; i < n; i++) invalidate_buf(bufs[i]);
    }
    C_ORIG(DeleteBuffers, n, bufs);
}

static void hook_ActiveTexture(GLenum tex) {
    C_ORIG(ActiveTexture, tex);
    if (!g_in_pass) g_active_tex = tex;
}

static void hook_TexParameteri(GLenum target, GLenum pname, GLint param) {
    if (g_orig_TexParameteri) g_orig_TexParameteri(target, pname, param);
    else glTexParameteri(target, pname, param);
    if (!g_cfg_enabled || g_in_pass || target != GL_TEXTURE_2D || pname != GL_TEXTURE_MIN_FILTER) return;
    GLuint tex = (g_active_tex >= GL_TEXTURE0 && g_active_tex < GL_TEXTURE0 + 8)
                 ? g_bound_tex[g_active_tex - GL_TEXTURE0] : 0;
    if (!tex || is_internal_tex(tex) || tex >= AF_BIT_WORDS * 32u) return;
    if (param == GL_NEAREST || param == GL_NEAREST_MIPMAP_NEAREST) {
        g_aniso_near[tex >> 5] |= (1u << (tex & 31));
    }
}

static void hook_BindTexture(GLenum target, GLuint tex) {
    C_ORIG(BindTexture, target, tex);
    if (!g_in_pass && target == GL_TEXTURE_2D) {
        if (g_active_tex >= GL_TEXTURE0 && g_active_tex < GL_TEXTURE0 + 8) {
            g_bound_tex[g_active_tex - GL_TEXTURE0] = tex;
        }
        if (g_cfg_enabled && g_aniso > 1 && tex > 0 && !is_internal_tex(tex) &&
            tex < AF_BIT_WORDS * 32u &&
            !(g_aniso_done[tex >> 5] & (1u << (tex & 31))) &&
            !(g_aniso_near[tex >> 5] & (1u << (tex & 31)))) {
            init_aniso_once();
            if (g_af_ok) {
                g_aniso_done[tex >> 5] |= (1u << (tex & 31));
                glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MAX_ANISOTROPY_EXT, g_af_eff);
            }
        }
    }
}

static void hook_BindFramebuffer(GLenum target, GLuint fb) {
    if (!g_in_pass && target == GL_FRAMEBUFFER) {
        if (g_fb_log_cnt < 16 && g_frame_no >= 2) {
            int seen = 0;
            for (int i = 0; i < g_fb_log_cnt; i++) if (g_fb_log_seen[i] == fb) { seen = 1; break; }
            if (!seen) {
                g_fb_log_seen[g_fb_log_cnt++] = fb;
                char fm[96]; snprintf(fm, sizeof(fm), "v3-fb f=%u fb=%u vp=%dx%d r3d=%d",
                                      g_frame_no, (unsigned)fb, (int)g_vp_w, (int)g_vp_h, g_rt_3d_active); glog(fm);
            }
        }
        g_game_cur_fbo = fb;
        if (fb == 0 && g_rt_3d_active && !g_frame_composited) {
            C_ORIG(BindFramebuffer, target, g_rt_3d.fbo);
            return;
        }
    }
    C_ORIG(BindFramebuffer, target, fb);
}

static void hook_Scissor(GLint x, GLint y, GLsizei w, GLsizei h) {
    if (!g_in_pass && g_rt_3d_active && g_game_cur_fbo == 0 && g_rt_3d_full_w > 0 && g_rt_3d_full_h > 0) {
        int sx = (int)((long long)x * g_rt_3d.w / g_rt_3d_full_w);
        int sy = (int)((long long)y * g_rt_3d.h / g_rt_3d_full_h);
        int sw = (int)((long long)w * g_rt_3d.w / g_rt_3d_full_w);
        int sh = (int)((long long)h * g_rt_3d.h / g_rt_3d_full_h);
        C_ORIG(Scissor, sx, sy, sw, sh);
        return;
    }
    C_ORIG(Scissor, x, y, w, h);
}

static void hook_Viewport(GLint x, GLint y, GLsizei w, GLsizei h) {
    if (!g_in_pass) {
        g_vp_x = x; g_vp_y = y; g_vp_w = w; g_vp_h = h;
        if (w > g_max_vp_w) g_max_vp_w = w;
        if (h > g_max_vp_h) g_max_vp_h = h;
        if (g_rt_3d_active && g_game_cur_fbo == 0 && g_rt_3d_full_w > 0 && g_rt_3d_full_h > 0) {
            int sx = (int)((long long)x * g_rt_3d.w / g_rt_3d_full_w);
            int sy = (int)((long long)y * g_rt_3d.h / g_rt_3d_full_h);
            int sw = (int)((long long)w * g_rt_3d.w / g_rt_3d_full_w);
            int sh = (int)((long long)h * g_rt_3d.h / g_rt_3d_full_h);
            if (sw < 1) sw = 1;
            if (sh < 1) sh = 1;
            C_ORIG(Viewport, sx, sy, sw, sh);
            return;
        }
    }
    C_ORIG(Viewport, x, y, w, h);
}

static void hook_Enable(GLenum cap) {
    C_ORIG(Enable, cap);
    if (!g_in_pass && cap == GL_BLEND) g_blend = 1;
}

static void hook_Disable(GLenum cap) {
    C_ORIG(Disable, cap);
    if (!g_in_pass && cap == GL_BLEND) g_blend = 0;
}

static void hook_DepthMask(GLboolean flag) {
    C_ORIG(DepthMask, flag);
    if (!g_in_pass) g_depth_mask = flag ? 1 : 0;
}

static void hook_CullFace(GLenum mode) {
    C_ORIG(CullFace, mode);
}

static void hook_FrontFace(GLenum mode) {
    C_ORIG(FrontFace, mode);
}

static void hook_Clear(GLbitfield mask) {
    static GLbitfield s_last_cm = 0xffffffffu; static int s_cm_log = 0;
    if (!g_in_pass) apply_pending_ui();
    if (!g_in_pass && s_cm_log < 6 && mask != s_last_cm) { char cm[96]; s_last_cm = mask; s_cm_log++; snprintf(cm, sizeof(cm), "clr mask=0x%x vp=%dx%d fc=%d w=%d", (unsigned)mask, (int)g_vp_w, (int)g_vp_h, g_frame_composited, g_world_draws); glog(cm); }
    if (!g_in_pass && (((mask & (GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)) == (GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)) || ((mask & GL_DEPTH_BUFFER_BIT) && g_frame_composited))) {
        if (g_vp_w >= 400 && g_vp_h >= 240 && (g_max_vp_w < 400 || g_vp_w * 4 >= g_max_vp_w * 3)) {
            begin_new_frame_state();
            if (g_rt_3d_active) {
                g_rt_3d_active = 0;
                if (g_game_cur_fbo == 0) C_ORIG(BindFramebuffer, GL_FRAMEBUFFER, 0);
            }
        }
    }
    if (!g_in_pass && g_game_cur_fbo == 0 && !g_frame_composited && !g_rt_3d_active &&
        g_world_draws == 0 &&
        (g_res_scale < 100 || need_post_fx()) &&
        (g_last_world_draws >= 3 || g_last_3d_draws >= 3) && g_vp_w >= 400 && g_vp_h >= 240 &&
        (g_max_vp_w < 400 || g_vp_w * 4 >= g_max_vp_w * 3) &&
        ((mask & GL_DEPTH_BUFFER_BIT) != 0)) {
        int pct = g_res_scale < 40 ? 40 : (g_res_scale > 100 ? 100 : g_res_scale);
        int rw = (pct == 100) ? g_vp_w : (((g_vp_w * pct + 50) / 100) & ~1);
        int rh = (pct == 100) ? g_vp_h : (((g_vp_h * pct + 50) / 100) & ~1);
        if (rw < 128) rw = 128;
        if (rh < 128) rh = 128;
        if (ensure_3d_rt(rw, rh)) {
            g_rt_3d_active = 1;
            g_rt_3d_full_w = g_vp_w;
            g_rt_3d_full_h = g_vp_h;
            C_ORIG(BindFramebuffer, GL_FRAMEBUFFER, g_rt_3d.fbo);
            C_ORIG(Viewport, 0, 0, g_rt_3d.w, g_rt_3d.h);
            mask |= GL_COLOR_BUFFER_BIT;
        }
    } else if (!g_in_pass && !g_rt_3d_active && g_vp_w >= 400 && g_vp_h >= 240) {
        static int g_r3d_skip_log = 0;
        static unsigned int g_r3d_skip_f = 0xffffffffu;
        if (g_r3d_skip_log < 12 || (g_frame_no % 240 == 0 && g_r3d_skip_f != (unsigned int)g_frame_no)) {
            char sm[192];
            snprintf(sm, sizeof(sm),
                     "v3-r3d-skip f=%u fb=%u mask=0x%x vp=%dx%d max=%d fc=%d npfx=%d res=%d lwd=%d l3d=%d wd=%d",
                     g_frame_no, (unsigned)g_game_cur_fbo, (unsigned)mask,
                     (int)g_vp_w, (int)g_vp_h, (int)g_max_vp_w, g_frame_composited,
                     need_post_fx(), g_res_scale, g_last_world_draws, g_last_3d_draws, g_world_draws);
            glog(sm);
            g_r3d_skip_log++;
            g_r3d_skip_f = (unsigned int)g_frame_no;
        }
    }
    C_ORIG(Clear, mask);
}

/* --- UI Hide & Draw Call Logger (Drive HUD Modding) --- */
#define DUMP_UI_DRAWS 1       /* 1 = catat draw call UI unik ke ui_draws.log */
#define HIDE_UI_MODE  0       /* default: 0=normal, 1=selektif, 2=sembunyi semua UI */
#define UI_LOG_PATH   "/sdcard/Trainz/ui_draws.log"
#define UI_HIDE_FLAG  "/sdcard/Trainz/hide_ui"

/* Isi dari hasil ui_draws.log untuk mode selektif (echo 2 > /sdcard/Trainz/hide_ui) */
static const char *const UI_HIDE_FS[] = { NULL }; /* mis. "hud_panel.fsh", NULL */
static const unsigned int UI_HIDE_TEX[] = { 0 };  /* mis. 42, 43, 0 */

static int g_ui_hide_mode = HIDE_UI_MODE;
static unsigned int g_ui_hide_last_f = 0xffffffffu;

static void ui_poll_hide_flag(void) {
    if (g_frame_no != g_ui_hide_last_f && (g_frame_no == 0 || (g_frame_no % 30u) == 0u)) {
        g_ui_hide_last_f = g_frame_no;
        FILE *fp = fopen(UI_HIDE_FLAG, "r");
        if (!fp) {
            g_ui_hide_mode = HIDE_UI_MODE;
            return;
        }
        char buf[8];
        size_t n = fread(buf, 1, sizeof(buf) - 1, fp);
        fclose(fp);
        buf[n] = '\0';
        if (n == 0 || buf[0] == '1') g_ui_hide_mode = 2;
        else if (buf[0] == '2')      g_ui_hide_mode = 1;
        else if (buf[0] == '0')      g_ui_hide_mode = 0;
        else                         g_ui_hide_mode = HIDE_UI_MODE;
    }
}

static int ui_match_selective(const struct ProgRec *pr, unsigned int tex0) {
    if (pr && pr->fs_name[0]) {
        for (int i = 0; UI_HIDE_FS[i] != NULL; i++) {
            if (strcmp(pr->fs_name, UI_HIDE_FS[i]) == 0) return 1;
        }
    }
    if (tex0 != 0) {
        for (int i = 0; UI_HIDE_TEX[i] != 0; i++) {
            if (UI_HIDE_TEX[i] == tex0) return 1;
        }
    }
    return 0;
}

#if DUMP_UI_DRAWS
struct UiSeenRec {
    unsigned int prog;
    unsigned int tex;
    int          cnt;
    int          bl;
    int          dm;
    unsigned int fb;
    int          is_ui;
    int          is_ortho;
};
static pthread_mutex_t g_ui_log_mu = PTHREAD_MUTEX_INITIALIZER;
static struct UiSeenRec g_ui_seen[300];
static int g_ui_seen_cnt = 0;
static int g_ui_log_started = 0;

static void ui_log_unique(const struct ProgRec *pr, int is_indexed, GLenum mode,
                          GLint first, GLsizei count, unsigned int tex0,
                          unsigned int tcur, int at_idx, int is_ui, int is_ortho,
                          int got_mvp, const float mvp[16]) {
    pthread_mutex_lock(&g_ui_log_mu);
    if (g_ui_seen_cnt >= 300) {
        pthread_mutex_unlock(&g_ui_log_mu);
        return;
    }
    for (int i = 0; i < g_ui_seen_cnt; i++) {
        const struct UiSeenRec *r = &g_ui_seen[i];
        if (r->prog == (unsigned int)pr->id && r->tex == tex0 &&
            r->cnt == (int)count && r->bl == g_blend && r->dm == g_depth_mask &&
            r->fb == (unsigned int)g_game_cur_fbo && r->is_ui == is_ui &&
            r->is_ortho == is_ortho) {
            pthread_mutex_unlock(&g_ui_log_mu);
            return;
        }
    }
    struct UiSeenRec *nr = &g_ui_seen[g_ui_seen_cnt++];
    nr->prog = (unsigned int)pr->id;
    nr->tex = tex0;
    nr->cnt = (int)count;
    nr->bl = g_blend;
    nr->dm = g_depth_mask;
    nr->fb = (unsigned int)g_game_cur_fbo;
    nr->is_ui = is_ui;
    nr->is_ortho = is_ortho;

    char line[384];
    float sx = got_mvp ? mvp[0]  : 0.0f;
    float sy = got_mvp ? mvp[5]  : 0.0f;
    float mx = got_mvp ? mvp[12] : 0.0f;
    float my = got_mvp ? mvp[13] : 0.0f;
    snprintf(line, sizeof(line),
             "ui-draw f=%u fb=%u vp=%dx%d p=%u role=%d ui=%d ort=%d idx=%d mode=0x%x first=%d cnt=%d bl=%d dm=%d wd=%d fc=%d at=%d tex0=%u tcur=%u m=%d sc=(%.3f,%.3f) tr=(%.2f,%.2f) vs=%s fs=%s",
             (unsigned int)g_frame_no, (unsigned int)g_game_cur_fbo,
             (int)g_vp_w, (int)g_vp_h, (unsigned int)pr->id, (int)pr->role,
             is_ui, is_ortho, is_indexed, (unsigned int)mode,
             (int)first, (int)count, g_blend, g_depth_mask,
             g_world_draws, g_frame_composited, at_idx, tex0, tcur,
             got_mvp, sx, sy, mx, my,
             pr->vs_name[0] ? pr->vs_name : "-",
             pr->fs_name[0] ? pr->fs_name : "-");

    ensure_dir(BASE_DIR);
    FILE *fp = fopen(UI_LOG_PATH, g_ui_log_started ? "a" : "w");
    if (fp) {
        fprintf(fp, "%s\n", line);
        fclose(fp);
        g_ui_log_started = 1;
    }
    pthread_mutex_unlock(&g_ui_log_mu);
}
#endif

static int ui_filter_draw(int is_indexed, GLenum mode, GLint first, GLsizei count) {
    if (g_in_pass || !g_cur_prog || count <= 0) return 0;
    ui_poll_hide_flag();

    struct ProgRec *pr = prog_slot(g_cur_prog, 0);
    if (!pr || !pr->linked || pr->role == ROLE_SKY) return 0;

    int is_ui = (pr->role == ROLE_IGNORE || pr->is_ui);
    int is_ortho = 0;
    float mvp[16];
    int got_mvp = 0;
    if (pr->has_mvp) {
        memcpy(mvp, pr->last_mvp, sizeof(mvp));
        got_mvp = 1;
    } else if (pr->has_vp && pr->has_model) {
        mat4_mul(pr->last_vp, pr->last_model, mvp);
        got_mvp = 1;
    } else if (pr->has_proj && pr->has_mv) {
        mat4_mul(pr->last_proj, pr->last_mv, mvp);
        got_mvp = 1;
    }
    if (!is_ui && got_mvp && is_ortho_matrix(mvp)) is_ortho = 1;
    if (!is_ui && !is_ortho) return 0;

    int need_tex = (g_ui_hide_mode == 1);
#if DUMP_UI_DRAWS
    if (g_ui_seen_cnt < 300) need_tex = 1;
#endif
    unsigned int tex0 = 0, tcur = 0;
    int at_idx = 0;
    if (need_tex) {
        GLint prev_at = GL_TEXTURE0, b0 = 0, bc = 0;
        glGetIntegerv(GL_ACTIVE_TEXTURE, &prev_at);
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &bc);
        if (prev_at == GL_TEXTURE0) {
            b0 = bc;
        } else {
            glActiveTexture(GL_TEXTURE0);
            glGetIntegerv(GL_TEXTURE_BINDING_2D, &b0);
            glActiveTexture((GLenum)prev_at);
        }
        tex0 = (unsigned int)b0;
        tcur = (unsigned int)bc;
        at_idx = (int)(prev_at - GL_TEXTURE0);
    }

#if DUMP_UI_DRAWS
    ui_log_unique(pr, is_indexed, mode, first, count, tex0, tcur, at_idx, is_ui, is_ortho, got_mvp, mvp);
#else
    (void)is_indexed; (void)mode; (void)first; (void)tcur; (void)at_idx;
#endif

    if (g_vp_w < 400 || g_vp_h < 240) return 0;
    if (g_ui_hide_mode == 2) return 1;
    if (g_ui_hide_mode == 1 && ui_match_selective(pr, tex0)) return 1;
    return 0;
}

static void hook_DrawElements(GLenum mode, GLsizei count, GLenum type, const void *indices) {
    record_draw(1, mode, count, type, 0, indices);
    if (ui_filter_draw(1, mode, 0, count)) return;
    C_ORIG(DrawElements, mode, count, type, indices);
}

static void hook_DrawArrays(GLenum mode, GLint first, GLsizei count) {
    record_draw(0, mode, count, 0, first, NULL);
    if (ui_filter_draw(0, mode, first, count)) return;
    C_ORIG(DrawArrays, mode, first, count);
}

static EGLBoolean hook_eglChooseConfig(EGLDisplay dpy, const EGLint *attribs,
                                       EGLConfig *configs, EGLint config_size, EGLint *num_config) {
    if (g_orig_eglChooseConfig) return g_orig_eglChooseConfig(dpy, attribs, configs, config_size, num_config);
    return eglChooseConfig(dpy, attribs, configs, config_size, num_config);
}

static EGLBoolean hook_eglSwapBuffers(EGLDisplay dpy, EGLSurface surface) {
    if (!g_in_pass && g_cfg_enabled && (g_shadow_mode > 0 || need_post_depth()) && !g_frame_composited && g_world_draws >= 3) {
        run_deferred_shadow_composite("swap");
    }
    if (!g_in_pass && g_rt_3d_active) resolve_3d_fbo("swap");
    if (!g_in_pass && g_cfg_enabled && g_vsync >= 0 &&
        (g_vsync_applied != g_vsync || g_vsync_dpy != dpy || g_vsync_surf != surface)) {
        EGLint iv = g_vsync > 2 ? 2 : g_vsync;
        EGLBoolean ok = eglSwapInterval(dpy, iv);
        g_vsync_applied = g_vsync;
        g_vsync_dpy = dpy;
        g_vsync_surf = surface;
        char msg[96];
        snprintf(msg, sizeof(msg), "vsync set=%d ok=%d", iv, (int)ok);
        glog(msg);
    }
    begin_new_frame_state();
    if (g_orig_eglSwapBuffers) return g_orig_eglSwapBuffers(dpy, surface);
    return eglSwapBuffers(dpy, surface);
}

/* ---------- ELF GOT Installer (ARMv7 & ARM64) ---------- */

#ifndef R_AARCH64_GLOB_DAT
#define R_AARCH64_GLOB_DAT 1025
#endif
#ifndef R_AARCH64_JUMP_SLOT
#define R_AARCH64_JUMP_SLOT 1026
#endif

#if defined(__aarch64__) || defined(__LP64__)
typedef Elf64_Dyn  Gfx_Dyn;
typedef Elf64_Phdr Gfx_Phdr;
typedef Elf64_Half Gfx_Half;
typedef Elf64_Addr Gfx_Addr;
typedef Elf64_Sym  Gfx_Sym;
typedef Elf64_Rela Gfx_Rel;
#define GFX_R_TYPE(x)   ELF64_R_TYPE(x)
#define GFX_R_SYM(x)    ELF64_R_SYM(x)
#define GFX_DT_REL      DT_RELA
#define GFX_DT_RELSZ    DT_RELASZ
#define GFX_R_GLOB_DAT  R_AARCH64_GLOB_DAT
#define GFX_R_JUMP_SLOT R_AARCH64_JUMP_SLOT
#define GFX_ARCH_STR    "arm64"
#else
typedef Elf32_Dyn  Gfx_Dyn;
typedef Elf32_Phdr Gfx_Phdr;
typedef Elf32_Half Gfx_Half;
typedef Elf32_Addr Gfx_Addr;
typedef Elf32_Sym  Gfx_Sym;
typedef Elf32_Rel  Gfx_Rel;
#define GFX_R_TYPE(x)   ELF32_R_TYPE(x)
#define GFX_R_SYM(x)    ELF32_R_SYM(x)
#define GFX_DT_REL      DT_REL
#define GFX_DT_RELSZ    DT_RELSZ
#define GFX_R_GLOB_DAT  R_ARM_GLOB_DAT
#define GFX_R_JUMP_SLOT R_ARM_JUMP_SLOT
#define GFX_ARCH_STR    "arm32"
#endif

struct ModInfo {
    uintptr_t base, lo, hi;
    const Gfx_Dyn *dyn;
    int found;
};

static struct ModInfo g_target;
static struct ModInfo g_modern;

static int is_target_trainz(const char *nm) {
    if (!nm) return 0;
    return strstr(nm, "libtrainz_ang1gs.so") ||
           strstr(nm, "libtrainz_ang17tgs.so") ||
           strstr(nm, "libtrainz64.so");
}

static int phdr_cb(struct dl_phdr_info *info, size_t sz, void *data) {
    (void)sz; (void)data;
    if (!info->dlpi_name) return 0;
    struct ModInfo *dst = NULL;
    if (is_target_trainz(info->dlpi_name)) dst = &g_target;
    else if (strstr(info->dlpi_name, "libtrainz_modern.so")) dst = &g_modern;
    if (!dst) return 0;

    dst->base = (uintptr_t)info->dlpi_addr;
    dst->lo = UINTPTR_MAX;
    dst->hi = 0;
    dst->dyn = NULL;
    for (Gfx_Half i = 0; i < info->dlpi_phnum; i++) {
        const Gfx_Phdr *ph = &info->dlpi_phdr[i];
        if (ph->p_type == PT_LOAD) {
            uintptr_t a = dst->base + ph->p_vaddr;
            uintptr_t b = a + ph->p_memsz;
            if (a < dst->lo) dst->lo = a;
            if (b > dst->hi) dst->hi = b;
        } else if (ph->p_type == PT_DYNAMIC) {
            dst->dyn = (const Gfx_Dyn *)(dst->base + ph->p_vaddr);
        }
    }
    dst->found = (dst->dyn != NULL);
    return 0;
}

static uintptr_t dyn_ptr(const struct ModInfo *m, Gfx_Addr p) {
    if (!p) return 0;
    if (m->lo < m->hi && p >= m->lo && p < m->hi) return (uintptr_t)p;
    return m->base + (uintptr_t)p;
}

struct HookEntry {
    const char *sym;
    void       *repl;
    void      **orig;
};

static int scan_rel(const struct ModInfo *m, const Gfx_Rel *rels, size_t nrel,
                    const Gfx_Sym *syms, const char *strs, size_t strsz,
                    struct HookEntry *hs, size_t nh, int check_modern) {
    if (nrel > 200000) return 0;
    long pgsz = sysconf(_SC_PAGESIZE);
    if (pgsz <= 0) pgsz = 4096;
    int patched = 0;
    for (size_t i = 0; i < nrel; i++) {
        unsigned t = (unsigned)GFX_R_TYPE(rels[i].r_info);
        if (t != GFX_R_GLOB_DAT && t != GFX_R_JUMP_SLOT) continue;
        const Gfx_Sym *sym = &syms[GFX_R_SYM(rels[i].r_info)];
        if (sym->st_name >= strsz) continue;
        const char *nm = strs + sym->st_name;
        for (size_t k = 0; k < nh; k++) {
            if (strcmp(nm, hs[k].sym) != 0) continue;
            uintptr_t sa = m->base + (uintptr_t)rels[i].r_offset;
            if (m->lo < m->hi && (sa < m->lo || sa + sizeof(uintptr_t) > m->hi)) continue;
            uintptr_t *slot = (uintptr_t *)sa;
            uintptr_t cur = *slot;
            if (!cur) continue;
            if (check_modern) {
                if (g_modern.found && strcmp(nm, "glShaderSource") == 0) {
                    if (cur >= g_modern.lo && cur < g_modern.hi) return 1;
                    if (cur != (uintptr_t)hs[k].repl) return -1;
                }
                continue;
            }
            if (cur == (uintptr_t)hs[k].repl) continue;
            uintptr_t pg = sa & ~((uintptr_t)pgsz - 1);
            if (mprotect((void *)pg, (size_t)pgsz, PROT_READ | PROT_WRITE) != 0) continue;
            if (*hs[k].orig == NULL) *hs[k].orig = (void *)cur;
            *slot = (uintptr_t)hs[k].repl;
            __sync_synchronize();
            patched++;
        }
    }
    return patched;
}

static int is_sys_lib(const char *nm) {
    if (!nm || !nm[0]) return 1;
    return strncmp(nm, "/system/", 8) == 0 ||
           strncmp(nm, "/vendor/", 8) == 0 ||
           strncmp(nm, "/apex/", 6) == 0 ||
           strncmp(nm, "/product/", 9) == 0 ||
           strncmp(nm, "/system_ext/", 12) == 0 ||
           strncmp(nm, "/odm/", 5) == 0;
}

static int scan_rel_egl(const struct ModInfo *m, const char *libname,
                        const Gfx_Rel *rels, size_t nrel,
                        const Gfx_Sym *syms, const char *strs, size_t strsz,
                        struct HookEntry *hs, size_t nh) {
    if (nrel > 200000) return 0;
    long pgsz = sysconf(_SC_PAGESIZE);
    if (pgsz <= 0) pgsz = 4096;
    int patched = 0;
    for (size_t i = 0; i < nrel; i++) {
        unsigned t = (unsigned)GFX_R_TYPE(rels[i].r_info);
        if (t != GFX_R_GLOB_DAT && t != GFX_R_JUMP_SLOT) continue;
        const Gfx_Sym *sym = &syms[GFX_R_SYM(rels[i].r_info)];
        if (sym->st_name >= strsz) continue;
        const char *nm = strs + sym->st_name;
        for (size_t k = 0; k < nh; k++) {
            if (strcmp(nm, hs[k].sym) != 0) continue;
            uintptr_t sa = m->base + (uintptr_t)rels[i].r_offset;
            if (m->lo < m->hi && (sa < m->lo || sa + sizeof(uintptr_t) > m->hi)) continue;
            uintptr_t *slot = (uintptr_t *)sa;
            uintptr_t cur = *slot;
            if (!cur || cur == (uintptr_t)hs[k].repl) continue;
            uintptr_t pg = sa & ~((uintptr_t)pgsz - 1);
            if (mprotect((void *)pg, (size_t)pgsz, PROT_READ | PROT_WRITE) != 0) continue;
            if (*hs[k].orig == NULL) *hs[k].orig = (void *)cur;
            *slot = (uintptr_t)hs[k].repl;
            __sync_synchronize();
            patched++;
            char msg[320];
            snprintf(msg, sizeof(msg), "egl-hook sym=%s lib=%s", nm, libname);
            glog(msg);
        }
    }
    return patched;
}

struct EglScanCtx { int patched; };

static int extra_egl_cb(struct dl_phdr_info *info, size_t sz, void *data) {
    (void)sz;
    struct EglScanCtx *ctx = (struct EglScanCtx *)data;
    const char *nm = info->dlpi_name;
    if (is_sys_lib(nm)) return 0;
    if (strstr(nm, "libtrainz_gfx.so")) return 0;
    if (is_target_trainz(nm)) return 0;

    struct ModInfo mi;
    memset(&mi, 0, sizeof(mi));
    mi.base = (uintptr_t)info->dlpi_addr;
    mi.lo = UINTPTR_MAX;
    for (Gfx_Half i = 0; i < info->dlpi_phnum; i++) {
        const Gfx_Phdr *ph = &info->dlpi_phdr[i];
        if (ph->p_type == PT_LOAD) {
            uintptr_t a = mi.base + ph->p_vaddr;
            uintptr_t b = a + ph->p_memsz;
            if (a < mi.lo) mi.lo = a;
            if (b > mi.hi) mi.hi = b;
        } else if (ph->p_type == PT_DYNAMIC) {
            mi.dyn = (const Gfx_Dyn *)(mi.base + ph->p_vaddr);
        }
    }
    if (!mi.dyn) return 0;

    uintptr_t str_p = 0, sym_p = 0, rel_p = 0, jmp_p = 0, plt_rel = 0;
    size_t str_sz = 0, rel_sz = 0, jmp_sz = 0;
    for (const Gfx_Dyn *d = mi.dyn; d->d_tag != DT_NULL; d++) {
        switch (d->d_tag) {
            case DT_STRTAB:   str_p = dyn_ptr(&mi, d->d_un.d_ptr); break;
            case DT_STRSZ:    str_sz = (size_t)d->d_un.d_val; break;
            case DT_SYMTAB:   sym_p = dyn_ptr(&mi, d->d_un.d_ptr); break;
            case GFX_DT_REL:   rel_p = dyn_ptr(&mi, d->d_un.d_ptr); break;
            case GFX_DT_RELSZ: rel_sz = (size_t)d->d_un.d_val; break;
            case DT_JMPREL:   jmp_p = dyn_ptr(&mi, d->d_un.d_ptr); break;
            case DT_PLTRELSZ: jmp_sz = (size_t)d->d_un.d_val; break;
            case DT_PLTREL:   plt_rel = (uintptr_t)d->d_un.d_val; break;
            default: break;
        }
    }
    if (!str_p || !sym_p || !str_sz) return 0;

    struct HookEntry hs_egl[] = {
        { "eglChooseConfig", (void *)hook_eglChooseConfig, (void **)&g_orig_eglChooseConfig },
        { "eglSwapBuffers",  (void *)hook_eglSwapBuffers,  (void **)&g_orig_eglSwapBuffers },
    };
    if (rel_p && rel_sz) {
        ctx->patched += scan_rel_egl(&mi, nm, (const Gfx_Rel *)rel_p, rel_sz / sizeof(Gfx_Rel),
                                     (const Gfx_Sym *)sym_p, (const char *)str_p, str_sz, hs_egl, 2);
    }
    if (jmp_p && jmp_sz && (plt_rel == 0 || plt_rel == GFX_DT_REL)) {
        ctx->patched += scan_rel_egl(&mi, nm, (const Gfx_Rel *)jmp_p, jmp_sz / sizeof(Gfx_Rel),
                                     (const Gfx_Sym *)sym_p, (const char *)str_p, str_sz, hs_egl, 2);
    }
    return 0;
}

static void scan_extra_egl_hooks(void) {
    struct EglScanCtx ctx = { 0 };
    dl_iterate_phdr(extra_egl_cb, &ctx);
}

static int try_install(int wait_modern) {
    memset(&g_target, 0, sizeof(g_target));
    memset(&g_modern, 0, sizeof(g_modern));
    dl_iterate_phdr(phdr_cb, NULL);
    if (!g_target.found) return 0;

    uintptr_t str_p = 0, sym_p = 0, rel_p = 0, jmp_p = 0, plt_rel = 0;
    size_t str_sz = 0, rel_sz = 0, jmp_sz = 0;
    for (const Gfx_Dyn *d = g_target.dyn; d->d_tag != DT_NULL; d++) {
        switch (d->d_tag) {
            case DT_STRTAB:   str_p = dyn_ptr(&g_target, d->d_un.d_ptr); break;
            case DT_STRSZ:    str_sz = (size_t)d->d_un.d_val; break;
            case DT_SYMTAB:   sym_p = dyn_ptr(&g_target, d->d_un.d_ptr); break;
            case GFX_DT_REL:   rel_p = dyn_ptr(&g_target, d->d_un.d_ptr); break;
            case GFX_DT_RELSZ: rel_sz = (size_t)d->d_un.d_val; break;
            case DT_JMPREL:   jmp_p = dyn_ptr(&g_target, d->d_un.d_ptr); break;
            case DT_PLTRELSZ: jmp_sz = (size_t)d->d_un.d_val; break;
            case DT_PLTREL:   plt_rel = (uintptr_t)d->d_un.d_val; break;
            default: break;
        }
    }
    if (!str_p || !sym_p || !str_sz) return 0;

    struct HookEntry hs[] = {
        { "glShaderSource",             (void *)hook_ShaderSource,             (void **)&g_orig_ShaderSource },
        { "glCompileShader",            (void *)hook_CompileShader,            (void **)&g_orig_CompileShader },
        { "glAttachShader",             (void *)hook_AttachShader,             (void **)&g_orig_AttachShader },
        { "glLinkProgram",              (void *)hook_LinkProgram,              (void **)&g_orig_LinkProgram },
        { "glUseProgram",               (void *)hook_UseProgram,               (void **)&g_orig_UseProgram },
        { "glDeleteShader",             (void *)hook_DeleteShader,             (void **)&g_orig_DeleteShader },
        { "glDeleteProgram",            (void *)hook_DeleteProgram,            (void **)&g_orig_DeleteProgram },
        { "glUniformMatrix4fv",         (void *)hook_UniformMatrix4fv,         (void **)&g_orig_UniformMatrix4fv },
        { "glUniform3fv",               (void *)hook_Uniform3fv,               (void **)&g_orig_Uniform3fv },
        { "glUniform3f",                (void *)hook_Uniform3f,                (void **)&g_orig_Uniform3f },
        { "glUniform4fv",               (void *)hook_Uniform4fv,               (void **)&g_orig_Uniform4fv },
        { "glUniform4f",                (void *)hook_Uniform4f,                (void **)&g_orig_Uniform4f },
        { "glUniform1i",                (void *)hook_Uniform1i,                (void **)&g_orig_Uniform1i },
        { "glUniform1f",                (void *)hook_Uniform1f,                (void **)&g_orig_Uniform1f },
        { "glVertexAttribPointer",      (void *)hook_VertexAttribPointer,      (void **)&g_orig_VertexAttribPointer },
        { "glEnableVertexAttribArray",  (void *)hook_EnableVertexAttribArray,  (void **)&g_orig_EnableVertexAttribArray },
        { "glDisableVertexAttribArray", (void *)hook_DisableVertexAttribArray, (void **)&g_orig_DisableVertexAttribArray },
        { "glBindBuffer",               (void *)hook_BindBuffer,               (void **)&g_orig_BindBuffer },
        { "glBufferData",               (void *)hook_BufferData,               (void **)&g_orig_BufferData },
        { "glBufferSubData",            (void *)hook_BufferSubData,            (void **)&g_orig_BufferSubData },
        { "glDeleteBuffers",            (void *)hook_DeleteBuffers,            (void **)&g_orig_DeleteBuffers },
        { "glActiveTexture",            (void *)hook_ActiveTexture,            (void **)&g_orig_ActiveTexture },
        { "glBindTexture",              (void *)hook_BindTexture,              (void **)&g_orig_BindTexture },
        { "glTexParameteri",            (void *)hook_TexParameteri,            (void **)&g_orig_TexParameteri },
        { "eglChooseConfig",            (void *)hook_eglChooseConfig,            (void **)&g_orig_eglChooseConfig },
        { "eglSwapBuffers",             (void *)hook_eglSwapBuffers,             (void **)&g_orig_eglSwapBuffers },
        { "glViewport",                 (void *)hook_Viewport,                 (void **)&g_orig_Viewport },
        { "glEnable",                   (void *)hook_Enable,                   (void **)&g_orig_Enable },
        { "glDisable",                  (void *)hook_Disable,                  (void **)&g_orig_Disable },
        { "glDepthMask",                (void *)hook_DepthMask,                (void **)&g_orig_DepthMask },
        { "glCullFace",                 (void *)hook_CullFace,                 (void **)&g_orig_CullFace },
        { "glFrontFace",                (void *)hook_FrontFace,                (void **)&g_orig_FrontFace },
        { "glClear",                    (void *)hook_Clear,                    (void **)&g_orig_Clear },
        { "glBindFramebuffer",          (void *)hook_BindFramebuffer,          (void **)&g_orig_BindFramebuffer },
        { "glScissor",                  (void *)hook_Scissor,                  (void **)&g_orig_Scissor },
        { "glDrawElements",             (void *)hook_DrawElements,             (void **)&g_orig_DrawElements },
        { "glDrawArrays",               (void *)hook_DrawArrays,               (void **)&g_orig_DrawArrays },
    };
    size_t nh = sizeof(hs) / sizeof(hs[0]);

    if (wait_modern && g_modern.found) {
        int chk = 0;
        if (rel_p && rel_sz) {
            chk = scan_rel(&g_target, (const Gfx_Rel *)rel_p, rel_sz / sizeof(Gfx_Rel),
                           (const Gfx_Sym *)sym_p, (const char *)str_p, str_sz, hs, 1, 1);
            if (chk < 0) return 0;
        }
        if (chk == 0 && jmp_p && jmp_sz && (plt_rel == 0 || plt_rel == GFX_DT_REL)) {
            chk = scan_rel(&g_target, (const Gfx_Rel *)jmp_p, jmp_sz / sizeof(Gfx_Rel),
                           (const Gfx_Sym *)sym_p, (const char *)str_p, str_sz, hs, 1, 1);
            if (chk < 0) return 0;
        }
    }

    int tot = 0;
    if (rel_p && rel_sz) {
        int r = scan_rel(&g_target, (const Gfx_Rel *)rel_p, rel_sz / sizeof(Gfx_Rel),
                         (const Gfx_Sym *)sym_p, (const char *)str_p, str_sz, hs, nh, 0);
        if (r > 0) tot += r;
    }
    if (jmp_p && jmp_sz && (plt_rel == 0 || plt_rel == GFX_DT_REL)) {
        int r = scan_rel(&g_target, (const Gfx_Rel *)jmp_p, jmp_sz / sizeof(Gfx_Rel),
                         (const Gfx_Sym *)sym_p, (const char *)str_p, str_sz, hs, nh, 0);
        if (r > 0) tot += r;
    }
    if (tot > 0) {
        g_installed = 1;
        size_t uniq = 0;
        char miss[192];
        size_t mp = 0;
        miss[0] = '\0';
        for (size_t k = 0; k < nh; k++) {
            if (*hs[k].orig != NULL) {
                uniq++;
            } else if (mp + strlen(hs[k].sym) + 2 < sizeof(miss)) {
                mp += (size_t)snprintf(miss + mp, sizeof(miss) - mp, "%s ", hs[k].sym);
            }
        }
        char msg[384];
        snprintf(msg, sizeof(msg),
                 "v3(%s) installed %u/%u hooks (%d slots, modern=%d dump=%d sh_mode=%d) miss=[%s]",
                 GFX_ARCH_STR, (unsigned)uniq, (unsigned)nh, tot, g_modern.found, g_cfg_dump, g_shadow_mode, miss);
        glog(msg);
    }
    if (g_installed && !g_orig_eglSwapBuffers) scan_extra_egl_hooks();
    return g_installed;
}

static void *init_thread(void *arg) {
    (void)arg;
    load_cfg();
    for (int i = 0; i < 80; i++) {
        int wait_mod = (i < 50);
        pthread_mutex_lock(&g_mu);
        int ok = g_installed ? 1 : try_install(wait_mod);
        pthread_mutex_unlock(&g_mu);
        if (ok) break;
        usleep(100000);
    }
    for (int j = 0; j < 20 && g_installed && !g_orig_eglSwapBuffers; j++) {
        usleep(250000);
        pthread_mutex_lock(&g_mu);
        scan_extra_egl_hooks();
        pthread_mutex_unlock(&g_mu);
    }
    return NULL;
}

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM *vm, void *reserved) {
    (void)vm; (void)reserved;
    pthread_t th;
    if (pthread_create(&th, NULL, init_thread, NULL) == 0) pthread_detach(th);
    return JNI_VERSION_1_6;
}

JNIEXPORT jint JNICALL
Java_com_n3vgames_android_trainz_TrainzGfx_installHooks(JNIEnv *env, jclass cls) {
    (void)env; (void)cls;
    load_cfg();
    pthread_mutex_lock(&g_mu);
    int ok = g_installed ? 1 : try_install(0);
    pthread_mutex_unlock(&g_mu);
    return ok;
}

__attribute__((visibility("default"))) void tsagfx_on_swap(void) {
    begin_new_frame_state();
}

JNIEXPORT void JNICALL
Java_com_n3vgames_android_trainz_TrainzGfx_onSwapBuffers(JNIEnv *env, jclass cls) {
    (void)env; (void)cls;
    begin_new_frame_state();
}
