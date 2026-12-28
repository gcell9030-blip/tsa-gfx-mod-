#define _GNU_SOURCE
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

#define TAG "TrainzGfx"
#define BASE_DIR "/sdcard/Trainz"
#define CFG_PATH "/sdcard/Trainz/gfx.cfg"
#define LOG_PATH "/sdcard/Trainz/gfx.log"
#define SH_DIR "/sdcard/Trainz/shaders"
#define DUMP_DIR "/sdcard/Trainz/shaders_dump"
#define MAX_SH_BYTES (512u * 1024u)
#define SH_CAP 256
#define PROG_CAP 256
#define MAX_ATTR 16
#define REC_CAP 4096

enum ProgRole {
    ROLE_UNKNOWN = 0,
    ROLE_IGNORE = 1,
    ROLE_SKY = 2,
    ROLE_WORLD = 3,
    ROLE_ALPHA = 4,
    ROLE_WORLD_SKIN = 5
};

typedef void (*pfn_ShaderSource)(GLuint, GLsizei, const GLchar *const *, const GLint *);
typedef void (*pfn_CompileShader)(GLuint);
typedef void (*pfn_AttachShader)(GLuint, GLuint);
typedef void (*pfn_LinkProgram)(GLuint);
typedef void (*pfn_UseProgram)(GLuint);
typedef void (*pfn_UniformMatrix4fv)(GLint, GLsizei, GLboolean, const GLfloat *);
typedef void (*pfn_Uniform3fv)(GLint, GLsizei, const GLfloat *);
typedef void (*pfn_Uniform3f)(GLint, GLfloat, GLfloat, GLfloat);
typedef void (*pfn_Uniform1i)(GLint, GLint);
typedef void (*pfn_Uniform1f)(GLint, GLfloat);
typedef void (*pfn_VertexAttribPointer)(GLuint, GLint, GLenum, GLboolean, GLsizei, const void *);
typedef void (*pfn_EnableVertexAttribArray)(GLuint);
typedef void (*pfn_DisableVertexAttribArray)(GLuint);
typedef void (*pfn_BindBuffer)(GLenum, GLuint);
typedef void (*pfn_BufferData)(GLenum, GLsizeiptr, const void *, GLenum);
typedef void (*pfn_DeleteBuffers)(GLsizei, const GLuint *);
typedef void (*pfn_ActiveTexture)(GLenum);
typedef void (*pfn_BindTexture)(GLenum, GLuint);
typedef void (*pfn_Viewport)(GLint, GLint, GLsizei, GLsizei);
typedef void (*pfn_Enable)(GLenum);
typedef void (*pfn_Disable)(GLenum);
typedef void (*pfn_DepthMask)(GLboolean);
typedef void (*pfn_Clear)(GLbitfield);
typedef void (*pfn_DrawElements)(GLenum, GLsizei, GLenum, const void *);
typedef void (*pfn_DrawArrays)(GLenum, GLint, GLsizei);

static pfn_ShaderSource g_orig_ShaderSource = NULL;
static pfn_CompileShader g_orig_CompileShader = NULL;
static pfn_AttachShader g_orig_AttachShader = NULL;
static pfn_LinkProgram g_orig_LinkProgram = NULL;
static pfn_UseProgram g_orig_UseProgram = NULL;
static pfn_UniformMatrix4fv g_orig_UniformMatrix4fv = NULL;
static pfn_Uniform3fv g_orig_Uniform3fv = NULL;
static pfn_Uniform3f g_orig_Uniform3f = NULL;
static pfn_Uniform1i g_orig_Uniform1i = NULL;
static pfn_Uniform1f g_orig_Uniform1f = NULL;
static pfn_VertexAttribPointer g_orig_VertexAttribPointer = NULL;
static pfn_EnableVertexAttribArray g_orig_EnableVertexAttribArray = NULL;
static pfn_DisableVertexAttribArray g_orig_DisableVertexAttribArray = NULL;
static pfn_BindBuffer g_orig_BindBuffer = NULL;
static pfn_BufferData g_orig_BufferData = NULL;
static pfn_DeleteBuffers g_orig_DeleteBuffers = NULL;
static pfn_ActiveTexture g_orig_ActiveTexture = NULL;
static pfn_BindTexture g_orig_BindTexture = NULL;
static pfn_Viewport g_orig_Viewport = NULL;
static pfn_Enable g_orig_Enable = NULL;
static pfn_Disable g_orig_Disable = NULL;
static pfn_DepthMask g_orig_DepthMask = NULL;
static pfn_Clear g_orig_Clear = NULL;
static pfn_DrawElements g_orig_DrawElements = NULL;
static pfn_DrawArrays g_orig_DrawArrays = NULL;

static pfn_Viewport g_sys_Viewport = NULL;
static pfn_ShaderSource g_sys_ShaderSource = NULL;
static pfn_CompileShader g_sys_CompileShader = NULL;
static pfn_UniformMatrix4fv g_sys_UniformMatrix4fv = NULL;
static int g_sys_inited = 0;
static int g_mod_vp = 0, g_mod_sh = 0, g_mod_m4 = 0;
static GLint g_vp_chk[4] = {0, 0, 0, 0};

static void init_sys_gl(void) {
    if (g_sys_inited) return;
    g_sys_inited = 1;
    void *h = dlopen("libGLESv2.so", RTLD_LAZY);
    if (h) {
        g_sys_Viewport = (pfn_Viewport)dlsym(h, "glViewport");
        g_sys_ShaderSource = (pfn_ShaderSource)dlsym(h, "glShaderSource");
        g_sys_CompileShader = (pfn_CompileShader)dlsym(h, "glCompileShader");
        g_sys_UniformMatrix4fv = (pfn_UniformMatrix4fv)dlsym(h, "glUniformMatrix4fv");
    }
}

#define SYS_C(fn, ...) ((g_sys_##fn ? g_sys_##fn : (g_orig_##fn ? g_orig_##fn : gl##fn))(__VA_ARGS__))

#define C_ORIG(fn, ...) ((g_orig_##fn ? g_orig_##fn : gl##fn)(__VA_ARGS__))

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_installed = 0;
static int g_cfg_enabled = 1;
static int g_cfg_dump = 0;
static int g_cfg_log = 1;
static int g_shadow_mode = 1;
static int g_sh_skip_blend = 0;
static int g_sh_dp_on = 1;
static int g_sh_cull = 1;
static int g_sh_cast_skin = 1;
static int g_sh_cast_alpha = 1;
static float g_sh_poly_f = 2.8f;
static float g_sh_poly_u = 5.5f;
static float g_sh_bias_scale = 1.80f;
static int g_sh_size = 2048;
static float g_sh_range = 55.0f;
static float g_sh_depth = 260.0f;
static float g_sh_str = 0.42f;
static float g_sh_bias = 0.00140f;
static int g_sh_far_on = 1;
static int g_sh_far_size = 1024;
static float g_sh_far_range = 320.0f;
static float g_sh_far_depth = 640.0f;
static float g_sh_far_focus = 0.66f;
static int g_fog_on = 1;
static float g_fog_start = 80.0f;
static float g_fog_end = 950.0f;
static float g_fog_density = 0.90f;
static float g_fog_curve = 3.2f;
static int g_fog_color_auto = 1;
static float g_fog_r = 0.66f;
static float g_fog_g = 0.79f;
static float g_fog_b = 0.93f;
static int g_sway_on = 0;
static float g_sway_amp = 1.0f;
static float g_sway_speed = 1.0f;
static int g_tsway_on = 1;
static float g_tsway_amp = 1.0f;
static float g_tsway_speed = 1.0f;
static int g_tsway_min_cnt = 120;
static int g_tsway_axis = 0;
static int g_aniso = 8;
static int g_msaa = 4;
static float g_gi_str = 0.00f;
static float g_scat_str = 0.25f;
static float g_grade_str = 0.00f;
static float g_sh_lift = 0.00f;
static int g_sh_skip_alpha_nocut = 1;
static int g_sh_obj_dp = 1;
static int g_sh_exact_prev = 1;
static int g_sh_fix_cam = 1;
static float g_mb_str = 0.00f;
static float g_mb_rad = 0.00f;
static float g_mb_speed = 0.00f;
static float g_mb_edge = 0.28f;
static uint32_t g_mb_last_f = 0;
static float g_spec_str = 0.00f;
static float g_spec_gloss = 0.55f;
static float g_fres_str = 0.00f;
static float g_ice_grade = 0.00f;
static float g_brightness = 1.00f;
static float g_contrast = 1.06f;
static float g_gamma = 1.00f;
static float g_saturation = 1.08f;
static time_t g_cfg_mtime = 0;
static uint32_t g_sway_frame = 0xFFFFFFFFu;
static int g_sway_mat_ok = 0;
static float g_sway_mat[16];

#define ANC_CAP 32
struct AncRec {
    GLuint vbo, ebo;
    GLsizei count;
    GLint first;
    const void *indices;
    const void *pos_ptr;
    float org[3];
};
static struct AncRec g_anc[ANC_CAP];
static int g_anc_cnt = 0;
static float g_sh_dp[3] = {0.0f, 0.0f, 0.0f};
static float g_dp_vel[3] = {0.0f, 0.0f, 0.0f};
static float g_dp_cand[3][3];
static int g_dp_cand_cnt = 0;
static int g_dp_locked = 0;
static int g_world_seen = 0;
static int g_sky_ord = 0;
static uint32_t g_st_rl_al = 0;
static uint32_t g_st_rl_sn = 0;
static uint32_t g_st_rl_ig = 0;
static uint32_t g_st_rl_un = 0;
static float g_sun_dir[3] = { 0.42f, 0.58f, 0.70f };
static int g_sh_sun_auto = 1;
static int g_sh_sun_flip = 0;
static int g_sh_auto_flip_neg = 1;
static float g_sh_alpha_cut = 0.40f;
static GLuint g_dp_aprog = 0;
static GLint g_dp_aloc_mvp = -1;
static GLint g_dp_aloc_tex = -1;
static GLint g_dp_aloc_cut = -1;
static GLuint g_bound_tex[8] = {0};
static uint32_t g_sun_ver = 1;
static GLuint g_light_seen_prog[6] = {0};
static int g_light_seen_cnt = 0;
static float g_sh_focus = 0.54f;
static float g_eff_sh_str = 0.42f;
static float g_live_sun[3] = { 0.0f, 0.0f, 0.0f };
static int g_live_sun_valid = 0;
static float g_last_log_sun[3] = { 0.0f, 0.0f, 0.0f };
static int g_sun_log_cnt = 0;
static float g_sh_center[3] = { 0.0f, 0.0f, 0.0f };

static uint32_t g_prog_ver = 1;
static struct timespec g_t0;
static int g_t0_ok = 0;

struct CamBasis {
    float r[3], u[3], f[3];
    float fx, fy, lf;
};

static struct CamBasis g_cam;
static int g_cam_valid = 0;
static int g_cam_logged = 0;
static int g_light_logged = 0;
static float g_light_mat[16];
static float g_light_mat_far[16];
static float g_sh_center_far[3];

static GLuint g_cur_prog = 0;
static GLuint g_cur_vbo = 0;
static GLuint g_cur_ebo = 0;
static GLenum g_active_tex = GL_TEXTURE0;
static int g_tex7_dirty = 0;
static int g_blend = 0;
static int g_depth_mask = 1;
static GLint g_vp_x = 0, g_vp_y = 0, g_vp_w = 0, g_vp_h = 0;
static GLint g_max_vp_w = 0, g_max_vp_h = 0;

struct AttrState {
    int enabled;
    GLuint vbo;
    GLint size;
    GLenum type;
    GLboolean norm;
    GLsizei stride;
    const void *ptr;
};
static struct AttrState g_attr[MAX_ATTR];

struct ShRec {
    GLuint id;
    int overridden;
    int is_alpha;
    int is_skinned;
    char name[64];
    char *orig_src;
};
static struct ShRec g_sh[SH_CAP];

struct ProgRec {
    GLuint prog;
    uint32_t ver;
    uint32_t sync_frame;
    int role;
    int is_skinned;
    GLint loc_time;
    GLint loc_mvp;
    GLint loc_pos;
    GLint loc_main_light;
    GLint loc_to_sh;
    GLint loc_sh_map;
    GLint loc_sh_on;
    GLint loc_sh_texel;
    GLint loc_sh_bias;
    GLint loc_sh_str;
    GLint loc_sh_dbg;
    GLint loc_to_sh_far;
    GLint loc_sh_map_far;
    GLint loc_sh_far_on;
    GLint loc_sh_texel_far;
    GLint loc_sh_bias_far;
    GLint loc_fog_on;
    GLint loc_fog_range;
    GLint loc_fog_col;
    GLint loc_fog_curve;
    GLint loc_cam_f;
    GLint loc_cam_r;
    GLint loc_cam_u;
    GLint loc_sun_dir;
    GLint loc_rt_fx;
    GLint loc_nmat;
    GLint loc_refl_fx;
    GLint loc_color_fx;
    int uv_queried;
    GLint loc_uv;
    GLint loc_diff;
    int diff_unit;
    uint32_t sun_ver;
    int has_mvp;
    int is_persp;
    float last_mvp[16];
    float last_to_sh[16];
    int has_raw_light;
    float raw_light[3];
};
static struct ProgRec g_pc[PROG_CAP];

struct DrawRec {
    int valid;
    int indexed;
    GLenum mode;
    GLsizei count;
    GLenum type;
    GLint first;
    const void *indices;
    GLuint vbo;
    GLuint ebo;
    GLint pos_size;
    GLenum pos_type;
    GLboolean pos_norm;
    GLsizei pos_stride;
    const void *pos_ptr;
    int role;
    int has_uv;
    GLuint uv_vbo;
    GLint uv_size;
    GLenum uv_type;
    GLboolean uv_norm;
    GLsizei uv_stride;
    const void *uv_ptr;
    GLuint tex0;
    float camrel_org[3];
    float camrel[16];
    float mvp[16];
    int has_mvp;
    float light_mvp[16];
};
static struct DrawRec g_rec[REC_CAP];
static int g_rec_cnt = 0;

static GLuint g_sh_fbo = 0;
static GLuint g_sh_tex = 0;
static GLuint g_sh_rb = 0;
static GLuint g_sh_far_fbo = 0;
static GLuint g_sh_far_tex = 0;
static GLuint g_sh_far_rb = 0;
static int g_sh_far_ready = 0;
static int g_sh_far_dirty = 1;
static uint32_t g_sh_far_last_f = 0;
static float g_sh_ren_center[3];
static float g_sh_ren_lmat[16];
static int g_sh_ren_valid = 0;
static float g_sh_far_ren_center[3];
static float g_sh_far_ren_lmat[16];
static GLuint g_dp_prog = 0;
static GLint g_dp_loc_mvp = -1;
static int g_sh_init_tried = 0;
static int g_sh_init_ok = 0;
static int g_sh_ready = 0;
static int g_in_sh_pass = 0;
static uint32_t g_frame_id = 1;

static uint32_t g_st_sky = 0;
static uint32_t g_st_played = 0;
static uint32_t g_st_sk_blend = 0;
static uint32_t g_st_sk_novbo = 0;
static uint32_t g_st_sk_noebo = 0;
static uint32_t g_st_sk_ortho = 0;
static uint32_t g_st_sk_role = 0;
static uint32_t g_st_inv_bd = 0;
static uint32_t g_st_inv_del = 0;
static uint32_t g_st_clr = 0;
static uint32_t g_st_clr_nod = 0;
static uint32_t g_st_draws = 0;
static uint32_t g_st_sk_vp = 0;
static uint32_t g_st_sk_pos = 0;
static uint32_t g_st_sk_dmask = 0;
static uint32_t g_st_rec_ok = 0;
static uint32_t g_st_sky_skip = 0;
static int g_world_logged = 0;
static int g_last_sky_w = 0;
static int g_state_synced = 0;
static int g_bl_logged = 0;
static uint32_t g_st_bl_pass = 0;
static uint32_t g_st_rec_drop = 0;

static void ensure_vp(void) {
    if (g_vp_w <= 0 || g_vp_h <= 0) {
        GLint vp[4] = {0, 0, 0, 0};
        glGetIntegerv(GL_VIEWPORT, vp);
        if (vp[2] > 0 && vp[3] > 0) {
            g_vp_x = vp[0]; g_vp_y = vp[1];
            g_vp_w = vp[2]; g_vp_h = vp[3];
            if (g_vp_w > g_max_vp_w) g_max_vp_w = g_vp_w;
            if (g_vp_h > g_max_vp_h) g_max_vp_h = g_vp_h;
        }
    }
}

static void sync_gl_state_once(void) {
    if (g_state_synced) return;
    g_state_synced = 1;
    g_blend = glIsEnabled(GL_BLEND) ? 1 : 0;
    GLboolean dm = GL_TRUE;
    glGetBooleanv(GL_DEPTH_WRITEMASK, &dm);
    g_depth_mask = dm ? 1 : 0;
}

static float gf_abs(float x) { return x < 0.0f ? -x : x; }
static float gf_clamp(float x, float a, float b) { return x < a ? a : (x > b ? b : x); }
static float gf_sqrt(float x) {
    if (!(x > 0.0f)) return 0.0f;
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    u = 0x1fc00000u + (u >> 1);
    float r = 0.0f;
    memcpy(&r, &u, sizeof(r));
    for (int i = 0; i < 4; i++) r = 0.5f * (r + x / r);
    return r;
}
static float gf_dot3(const float a[3], const float b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
static void gf_cross3(float o[3], const float a[3], const float b[3]) {
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
}
static float gf_norm3(float v[3]) {
    float l = gf_sqrt(gf_dot3(v, v));
    if (l > 1e-6f) {
        float il = 1.0f / l;
        v[0] *= il; v[1] *= il; v[2] *= il;
    }
    return l;
}
static void mat4_mul(float out[16], const float a[16], const float b[16]) {
    for (int c = 0; c < 4; c++) {
        for (int r = 0; r < 4; r++) {
            out[c * 4 + r] = a[0 * 4 + r] * b[c * 4 + 0]
                           + a[1 * 4 + r] * b[c * 4 + 1]
                           + a[2 * 4 + r] * b[c * 4 + 2]
                           + a[3 * 4 + r] * b[c * 4 + 3];
        }
    }
}
static int is_persp_mat(const float m[16]) {
    float l3 = m[3] * m[3] + m[7] * m[7] + m[11] * m[11];
    return l3 > 1e-4f;
}
static int extract_cam(const float m[16], struct CamBasis *cb) {
    float r[3] = { m[0], m[4], m[8] };
    float u[3] = { m[1], m[5], m[9] };
    float f[3] = { m[3], m[7], m[11] };
    float lr = gf_sqrt(gf_dot3(r, r));
    float lu = gf_sqrt(gf_dot3(u, u));
    float lf = gf_sqrt(gf_dot3(f, f));
    if (lr < 1e-4f || lu < 1e-4f || lf < 1e-4f) return 0;
    float fx = lr / lf, fy = lu / lf;
    if (fx < 0.15f || fx > 12.0f || fy < 0.15f || fy > 12.0f) return 0;
    r[0] /= lr; r[1] /= lr; r[2] /= lr;
    u[0] /= lu; u[1] /= lu; u[2] /= lu;
    f[0] /= lf; f[1] /= lf; f[2] /= lf;
    if (gf_abs(gf_dot3(r, u)) > 0.15f || gf_abs(gf_dot3(r, f)) > 0.15f || gf_abs(gf_dot3(u, f)) > 0.15f)
        return 0;
    float d = gf_dot3(u, r);
    u[0] -= r[0] * d; u[1] -= r[1] * d; u[2] -= r[2] * d;
    gf_norm3(u);
    float d1 = gf_dot3(f, r), d2 = gf_dot3(f, u);
    f[0] -= r[0] * d1 + u[0] * d2;
    f[1] -= r[1] * d1 + u[1] * d2;
    f[2] -= r[2] * d1 + u[2] * d2;
    gf_norm3(f);
    cb->r[0] = r[0]; cb->r[1] = r[1]; cb->r[2] = r[2];
    cb->u[0] = u[0]; cb->u[1] = u[1]; cb->u[2] = u[2];
    cb->f[0] = f[0]; cb->f[1] = f[1]; cb->f[2] = f[2];
    cb->fx = fx; cb->fy = fy; cb->lf = lf;
    return 1;
}
static void build_light_mat_ex(float out[16], float range, float depth) {
    float s[3] = { g_sun_dir[0], g_sun_dir[1], g_sun_dir[2] };
    if (gf_norm3(s) < 1e-4f) { s[0] = 0.42f; s[1] = 0.58f; s[2] = 0.70f; gf_norm3(s); }
    g_sun_dir[0] = s[0]; g_sun_dir[1] = s[1]; g_sun_dir[2] = s[2];
    static int s_up_alt = 0;
    float az = gf_abs(s[2]);
    if (!s_up_alt && az > 0.992f) s_up_alt = 1;
    else if (s_up_alt && az < 0.975f) s_up_alt = 0;
    float up[3] = { 0.0f, s_up_alt ? 1.0f : 0.0f, s_up_alt ? 0.0f : 1.0f };
    float lx[3], ly[3], lz[3];
    gf_cross3(lx, up, s); gf_norm3(lx);
    gf_cross3(ly, s, lx); gf_norm3(ly);
    lz[0] = -s[0]; lz[1] = -s[1]; lz[2] = -s[2];
    float sx = 1.0f / (2.0f * (range > 1.0f ? range : 48.0f));
    float sz = 1.0f / (depth > 1.0f ? depth : 220.0f);
    out[0]  = lx[0] * sx; out[1]  = ly[0] * sx; out[2]  = lz[0] * sz; out[3]  = 0.0f;
    out[4]  = lx[1] * sx; out[5]  = ly[1] * sx; out[6]  = lz[1] * sz; out[7]  = 0.0f;
    out[8]  = lx[2] * sx; out[9]  = ly[2] * sx; out[10] = lz[2] * sz; out[11] = 0.0f;
    out[12] = 0.5f;       out[13] = 0.5f;       out[14] = 0.5f;       out[15] = 1.0f;
}
static void build_light_mat(void) {
    build_light_mat_ex(g_light_mat, g_sh_range, g_sh_depth);
    build_light_mat_ex(g_light_mat_far, g_sh_far_range, g_sh_far_depth);
    g_sh_far_dirty = 1;
    g_sun_ver++;
}
static void build_camrel_ex(const struct CamBasis *cb, const float mvp[16], float camrel[16]) {
    float ifx = 1.0f / cb->fx, ify = 1.0f / cb->fy;
    for (int c = 0; c < 4; c++) {
        float e0 = mvp[c * 4 + 0] * ifx;
        float e1 = mvp[c * 4 + 1] * ify;
        float e2 = mvp[c * 4 + 3];
        camrel[c * 4 + 0] = cb->r[0] * e0 + cb->u[0] * e1 + cb->f[0] * e2;
        camrel[c * 4 + 1] = cb->r[1] * e0 + cb->u[1] * e1 + cb->f[1] * e2;
        camrel[c * 4 + 2] = cb->r[2] * e0 + cb->u[2] * e1 + cb->f[2] * e2;
        camrel[c * 4 + 3] = (c == 3) ? 1.0f : 0.0f;
    }
}
static void build_camrel(const float mvp[16], float camrel[16]) {
    build_camrel_ex(&g_cam, mvp, camrel);
}
static void build_nmat_from_camrel(const float cr[16], float nmat[9]) {
    for (int c = 0; c < 3; c++) {
        float x = cr[c * 4 + 0], y = cr[c * 4 + 1], z = cr[c * 4 + 2];
        float l = gf_sqrt(x * x + y * y + z * z);
        if (l > 1e-5f) {
            nmat[c * 3 + 0] = x / l;
            nmat[c * 3 + 1] = y / l;
            nmat[c * 3 + 2] = z / l;
        } else {
            nmat[c * 3 + 0] = (c == 0) ? 1.0f : 0.0f;
            nmat[c * 3 + 1] = (c == 1) ? 1.0f : 0.0f;
            nmat[c * 3 + 2] = (c == 2) ? 1.0f : 0.0f;
        }
    }
}
static void build_to_shadow_ex(const float mvp[16], float out[16], int use_dp, const float center[3], const float lmat[16]) {
    float camrel[16];
    build_camrel(mvp, camrel);
    if (use_dp && g_sh_dp_on) {
        camrel[12] += g_sh_dp[0];
        camrel[13] += g_sh_dp[1];
        camrel[14] += g_sh_dp[2];
    }
    camrel[12] -= center[0];
    camrel[13] -= center[1];
    camrel[14] -= center[2];
    mat4_mul(out, lmat, camrel);
}
static void build_to_shadow(const float mvp[16], float out[16], int use_dp) {
    if (g_sh_ren_valid) build_to_shadow_ex(mvp, out, use_dp, g_sh_ren_center, g_sh_ren_lmat);
    else build_to_shadow_ex(mvp, out, use_dp, g_sh_center, g_light_mat);
}
static void build_to_shadow_far(const float mvp[16], float out[16], int use_dp) {
    if (g_sh_far_ready) build_to_shadow_ex(mvp, out, use_dp, g_sh_far_ren_center, g_sh_far_ren_lmat);
    else build_to_shadow_ex(mvp, out, use_dp, g_sh_center_far, g_light_mat_far);
}
static void to_shadow_to_lmvp(const float ts[16], float lmvp[16]) {
    for (int c = 0; c < 4; c++) {
        for (int r = 0; r < 3; r++) {
            float v = 2.0f * ts[c * 4 + r];
            if (c == 3) v -= 1.0f;
            lmvp[c * 4 + r] = v;
        }
        lmvp[c * 4 + 3] = (c == 3) ? 1.0f : 0.0f;
    }
}

static void glog(const char *msg) {
    __android_log_print(ANDROID_LOG_INFO, TAG, "%s", msg);
    if (!g_cfg_log) return;
    FILE *f = fopen(LOG_PATH, "a");
    if (f) { fprintf(f, "%s\n", msg); fclose(f); }
}

static void load_cfg(void) {
    mkdir(BASE_DIR, 0755);
    if (access(BASE_DIR "/gfx_dump.flag", F_OK) == 0) g_cfg_dump = 1;
    FILE *f = fopen(CFG_PATH, "r");
    if (f) {
        char line[160];
        while (fgets(line, sizeof(line), f)) {
            char *eq = strchr(line, '=');
            if (!eq) continue;
            *eq = '\0';
            char *k = line;
            char *v = eq + 1;
            while (*k == ' ' || *k == '\t') k++;
            char *ke = k + strlen(k);
            while (ke > k && (ke[-1] == ' ' || ke[-1] == '\t' || ke[-1] == '\r')) *--ke = '\0';
            if (strcmp(k, "enabled") == 0) g_cfg_enabled = atoi(v) != 0;
            else if (strcmp(k, "dump") == 0) g_cfg_dump = atoi(v) != 0;
            else if (strcmp(k, "log") == 0) g_cfg_log = atoi(v) != 0;
            else if (strcmp(k, "shadow_mode") == 0) g_shadow_mode = atoi(v);
            else if (strcmp(k, "shadow_skip_blend") == 0) g_sh_skip_blend = atoi(v) != 0;
            else if (strcmp(k, "shadow_dp") == 0) g_sh_dp_on = atoi(v) != 0;
            else if (strcmp(k, "shadow_cull") == 0) g_sh_cull = atoi(v) != 0;
            else if (strcmp(k, "shadow_cast_skin") == 0) g_sh_cast_skin = atoi(v) != 0;
            else if (strcmp(k, "shadow_cast_alpha") == 0) g_sh_cast_alpha = atoi(v) != 0;
            else if (strcmp(k, "shadow_poly_f") == 0) g_sh_poly_f = strtof(v, NULL);
            else if (strcmp(k, "shadow_poly_u") == 0) g_sh_poly_u = strtof(v, NULL);
            else if (strcmp(k, "shadow_bias_scale") == 0) g_sh_bias_scale = strtof(v, NULL);
            else if (strcmp(k, "shadow_size") == 0) g_sh_size = atoi(v);
            else if (strcmp(k, "shadow_range") == 0) g_sh_range = strtof(v, NULL);
            else if (strcmp(k, "shadow_depth") == 0) g_sh_depth = strtof(v, NULL);
            else if (strcmp(k, "shadow_strength") == 0) g_sh_str = strtof(v, NULL);
            else if (strcmp(k, "shadow_bias") == 0) g_sh_bias = strtof(v, NULL);
            else if (strcmp(k, "sun_x") == 0) g_sun_dir[0] = strtof(v, NULL);
            else if (strcmp(k, "sun_y") == 0) g_sun_dir[1] = strtof(v, NULL);
            else if (strcmp(k, "sun_z") == 0) g_sun_dir[2] = strtof(v, NULL);
            else if (strcmp(k, "shadow_sun_auto") == 0) g_sh_sun_auto = atoi(v) != 0;
            else if (strcmp(k, "shadow_sun_flip") == 0) g_sh_sun_flip = atoi(v) != 0;
            else if (strcmp(k, "shadow_auto_flip_neg") == 0) g_sh_auto_flip_neg = atoi(v) != 0;
            else if (strcmp(k, "shadow_alpha_cut") == 0) g_sh_alpha_cut = strtof(v, NULL);
            else if (strcmp(k, "shadow_focus") == 0) g_sh_focus = strtof(v, NULL);
            else if (strcmp(k, "shadow_far_on") == 0) g_sh_far_on = atoi(v) != 0;
            else if (strcmp(k, "shadow_far_size") == 0) g_sh_far_size = atoi(v);
            else if (strcmp(k, "shadow_far_range") == 0) g_sh_far_range = strtof(v, NULL);
            else if (strcmp(k, "shadow_far_depth") == 0) g_sh_far_depth = strtof(v, NULL);
            else if (strcmp(k, "shadow_far_focus") == 0) g_sh_far_focus = strtof(v, NULL);
            else if (strcmp(k, "fog_on") == 0) g_fog_on = atoi(v) != 0;
            else if (strcmp(k, "fog_start") == 0) g_fog_start = strtof(v, NULL);
            else if (strcmp(k, "fog_end") == 0) g_fog_end = strtof(v, NULL);
            else if (strcmp(k, "fog_density") == 0) g_fog_density = strtof(v, NULL);
            else if (strcmp(k, "fog_color_auto") == 0) g_fog_color_auto = atoi(v) != 0;
            else if (strcmp(k, "fog_r") == 0) g_fog_r = strtof(v, NULL);
            else if (strcmp(k, "fog_g") == 0) g_fog_g = strtof(v, NULL);
            else if (strcmp(k, "fog_b") == 0) g_fog_b = strtof(v, NULL);
            else if (strcmp(k, "sway_on") == 0) g_sway_on = atoi(v) != 0;
            else if (strcmp(k, "sway_amp") == 0) g_sway_amp = strtof(v, NULL);
            else if (strcmp(k, "sway_speed") == 0) g_sway_speed = strtof(v, NULL);
            else if (strcmp(k, "fog_curve") == 0) g_fog_curve = strtof(v, NULL);
            else if (strcmp(k, "train_sway_on") == 0) g_tsway_on = atoi(v) != 0;
            else if (strcmp(k, "train_sway_amp") == 0) g_tsway_amp = strtof(v, NULL);
            else if (strcmp(k, "train_sway_speed") == 0) g_tsway_speed = strtof(v, NULL);
            else if (strcmp(k, "train_sway_min_cnt") == 0) g_tsway_min_cnt = atoi(v);
            else if (strcmp(k, "train_sway_axis") == 0) g_tsway_axis = atoi(v) != 0;
            else if (strcmp(k, "aniso") == 0) g_aniso = atoi(v);
            else if (strcmp(k, "aa_msaa") == 0) g_msaa = atoi(v);
            else if (strcmp(k, "gi_str") == 0) g_gi_str = strtof(v, NULL);
            else if (strcmp(k, "scatter_str") == 0) g_scat_str = strtof(v, NULL);
            else if (strcmp(k, "grade_str") == 0) g_grade_str = strtof(v, NULL);
            else if (strcmp(k, "shadow_lift") == 0) g_sh_lift = strtof(v, NULL);
            else if (strcmp(k, "shadow_skip_alpha_nocut") == 0) g_sh_skip_alpha_nocut = atoi(v) != 0;
            else if (strcmp(k, "shadow_obj_dp") == 0) g_sh_obj_dp = atoi(v) != 0;
            else if (strcmp(k, "shadow_exact_prev") == 0) g_sh_exact_prev = atoi(v) != 0;
            else if (strcmp(k, "shadow_fix_cam") == 0) g_sh_fix_cam = atoi(v) != 0;
            else if (strcmp(k, "motion_blur") == 0 || strcmp(k, "mb_cam") == 0) { float x = (float)atof(v); if (x < 0.0f) x = 0.0f; if (x > 1.5f) x = 1.5f; g_mb_str = x; }
            else if (strcmp(k, "mb_radial") == 0 || strcmp(k, "mb_speed") == 0) { float x = (float)atof(v); if (x < 0.0f) x = 0.0f; if (x > 2.0f) x = 2.0f; g_mb_speed = x; g_mb_rad = x; }
            else if (strcmp(k, "mb_edge") == 0) { float x = (float)atof(v); if (x < 0.05f) x = 0.05f; if (x > 0.55f) x = 0.55f; g_mb_edge = x; }
            else if (strcmp(k, "spec_str") == 0) g_spec_str = strtof(v, NULL);
            else if (strcmp(k, "spec_gloss") == 0) g_spec_gloss = strtof(v, NULL);
            else if (strcmp(k, "fresnel_str") == 0) g_fres_str = strtof(v, NULL);
            else if (strcmp(k, "ice_grade") == 0) g_ice_grade = strtof(v, NULL);
            else if (strcmp(k, "brightness") == 0) g_brightness = strtof(v, NULL);
            else if (strcmp(k, "contrast") == 0) g_contrast = strtof(v, NULL);
            else if (strcmp(k, "gamma") == 0) g_gamma = strtof(v, NULL);
            else if (strcmp(k, "saturation") == 0) g_saturation = strtof(v, NULL);
        }
        fclose(f);
    }
    if (g_sh_size < 256) g_sh_size = 256;
    if (g_sh_size > 2048) g_sh_size = 2048;
    g_sh_range = gf_clamp(g_sh_range, 15.0f, 600.0f);
    g_sh_depth = gf_clamp(g_sh_depth, 40.0f, 1200.0f);
    g_sh_focus = gf_clamp(g_sh_focus, 0.0f, 0.90f);
    g_sh_alpha_cut = gf_clamp(g_sh_alpha_cut, 0.0f, 0.95f);
    g_eff_sh_str = g_sh_str;
    g_sh_str = gf_clamp(g_sh_str, 0.0f, 0.90f);
    g_sh_bias = gf_clamp(g_sh_bias, 0.0002f, 0.03f);
    g_fog_start = gf_clamp(g_fog_start, 20.0f, 2000.0f);
    g_fog_end = gf_clamp(g_fog_end, g_fog_start + 50.0f, 6000.0f);
    g_fog_density = gf_clamp(g_fog_density, 0.0f, 1.0f);
    g_fog_r = gf_clamp(g_fog_r, 0.0f, 1.0f);
    g_fog_g = gf_clamp(g_fog_g, 0.0f, 1.0f);
    g_fog_b = gf_clamp(g_fog_b, 0.0f, 1.0f);
    g_sway_amp = gf_clamp(g_sway_amp, 0.0f, 2.0f);
    g_sway_on = 0;
    g_fog_curve = gf_clamp(g_fog_curve, 0.0f, 8.0f);
    g_tsway_amp = gf_clamp(g_tsway_amp, 0.0f, 2.5f);
    g_tsway_speed = gf_clamp(g_tsway_speed, 0.2f, 2.5f);
    if (g_tsway_min_cnt < 12) g_tsway_min_cnt = 12;
    if (g_tsway_min_cnt > 5000) g_tsway_min_cnt = 5000;
    if (g_aniso < 0) g_aniso = 0;
    if (g_aniso > 16) g_aniso = 16;
    if (g_msaa < 0) g_msaa = 0;
    if (g_msaa > 8) g_msaa = 8;
    g_gi_str = gf_clamp(g_gi_str, 0.0f, 1.5f);
    g_scat_str = gf_clamp(g_scat_str, 0.0f, 1.5f);
    g_grade_str = gf_clamp(g_grade_str, 0.0f, 1.5f);
    g_sh_lift = gf_clamp(g_sh_lift, 0.0f, 1.0f);
    g_spec_str = gf_clamp(g_spec_str, 0.0f, 2.0f);
    g_spec_gloss = gf_clamp(g_spec_gloss, 0.0f, 1.0f);
    g_fres_str = gf_clamp(g_fres_str, 0.0f, 2.0f);
    g_ice_grade = gf_clamp(g_ice_grade, 0.0f, 1.5f);
    g_brightness = gf_clamp(g_brightness, 0.40f, 2.00f);
    g_contrast = gf_clamp(g_contrast, 0.50f, 1.80f);
    g_gamma = gf_clamp(g_gamma, 0.50f, 2.00f);
    g_saturation = gf_clamp(g_saturation, 0.00f, 2.00f);
    build_light_mat();
    {
        struct stat st_cfg;
        if (stat(CFG_PATH, &st_cfg) == 0) g_cfg_mtime = st_cfg.st_mtime;
    }
    char msg[600];
    snprintf(msg, sizeof(msg),
             "=== TrainzGfx v2.33 mode=%d sz=%d rng=%.0f frng=%.0f dep=%.0f foc=%.2f auto=%d flipn=%d acut=%.2f str=%.2f bias=%.4f pf=%.1f pu=%.1f odp=%d exp=%d fxc=%d fog=%d(%.0f-%.0f,d=%.2f,c=%.1f) tsway=%d(a=%.2f,s=%.2f,mc=%d,ax=%d) aa=%d af=%d fx(gi=%.2f,sc=%.2f,gr=%.2f,lf=%.2f,skan=%d) rf(sp=%.2f,gl=%.2f,fr=%.2f,ig=%.2f) col(b=%.2f,c=%.2f,g=%.2f,s=%.2f) sun=(%.2f,%.2f,%.2f) ===",
             g_shadow_mode, g_sh_size, g_sh_range, g_sh_far_range, g_sh_depth, g_sh_focus, g_sh_sun_auto,
             g_sh_auto_flip_neg, g_sh_alpha_cut, g_sh_str, g_sh_bias, g_sh_poly_f, g_sh_poly_u, g_sh_obj_dp, g_sh_exact_prev, g_sh_fix_cam,
             g_fog_on, g_fog_start, g_fog_end, g_fog_density, g_fog_curve,
             g_tsway_on, g_tsway_amp, g_tsway_speed, g_tsway_min_cnt, g_tsway_axis,
             g_msaa, g_aniso,
             g_gi_str, g_scat_str, g_grade_str, g_sh_lift, g_sh_skip_alpha_nocut,
             g_spec_str, g_spec_gloss, g_fres_str, g_ice_grade,
             g_brightness, g_contrast, g_gamma, g_saturation,
             g_sun_dir[0], g_sun_dir[1], g_sun_dir[2]);
    glog(msg);
}

static float get_time_sec(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    if (!g_t0_ok) { g_t0 = now; g_t0_ok = 1; return 0.0f; }
    return (float)((double)(now.tv_sec - g_t0.tv_sec)
                 + (double)(now.tv_nsec - g_t0.tv_nsec) * 1e-9);
}

static uint32_t fnv1a(const char *s, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) { h ^= (uint8_t)s[i]; h *= 16777619u; }
    return h;
}

static void pick_name(const char *src, size_t len, char *out, size_t osz) {
    const char *p = src, *end = src + len;
    int lines = 0;
    while (p < end && lines < 80) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        size_t lsz = nl ? (size_t)(nl - p) : (size_t)(end - p);
        while (lsz > 0 && (p[lsz - 1] == '\r' || p[lsz - 1] == ' ')) lsz--;
        if (lsz > 6 && p[0] == '/' && p[1] == '/') {
            const char *q = p + 2;
            size_t qsz = lsz - 2;
            while (qsz > 0 && (*q == ' ' || *q == '\t')) { q++; qsz--; }
            if (qsz > 4 && (memcmp(q + qsz - 4, ".vsh", 4) == 0 ||
                            memcmp(q + qsz - 4, ".fsh", 4) == 0)) {
                const char *sl = q + qsz;
                while (sl > q && sl[-1] != '/') sl--;
                size_t nsz = (size_t)((q + qsz) - sl);
                if (nsz > 0 && nsz < osz) {
                    memcpy(out, sl, nsz); out[nsz] = '\0'; return;
                }
            }
        }
        if (lsz > 6 && p[0] == '#' && p[1] == ' ') {
            const char *q = p + 2;
            size_t qsz = lsz - 2;
            if (qsz > 4 && qsz < osz &&
                (memcmp(q + qsz - 4, "_vsh", 4) == 0 ||
                 memcmp(q + qsz - 4, "_fsh", 4) == 0)) {
                memcpy(out, q, qsz); out[qsz - 4] = '.'; out[qsz] = '\0'; return;
            }
        }
        if (!nl) break;
        p = nl + 1; lines++;
    }
    snprintf(out, osz, "unk_%08x.glsl", fnv1a(src, len));
}

static int is_ui_shader(const char *name, const char *src) {
    if (strcmp(name, "vsDiUI.vsh") == 0 || strcmp(name, "fsDiUI.fsh") == 0) return 1;
    if (strstr(src, "fsDiUI") || strstr(src, "vsDiUI")) return 1;
    if (strstr(src, "UIShader") || strstr(src, "uModernUiMode")) return 1;
    return 0;
}

static char *read_text_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    if (sz <= 0 || (size_t)sz > MAX_SH_BYTES) { fclose(f); return NULL; }
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t rd = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[rd] = '\0';
    if (out_len) *out_len = rd;
    return buf;
}

static int has_macro(const char *src, const char *m, size_t mlen) {
    const char *p = src;
    while ((p = strstr(p, "#define")) != NULL) {
        p += 7;
        while (*p == ' ' || *p == '\t') p++;
        if (strncmp(p, m, mlen) == 0 && !isalnum((unsigned char)p[mlen]) && p[mlen] != '_') return 1;
    }
    return 0;
}

static char *merge_defines(const char *orig, const char *ov, size_t ov_len) {
    if (strstr(ov, "@RAW")) return strdup(ov);
    const char *t = ov;
    while (*t == ' ' || *t == '\t' || *t == '\r' || *t == '\n') t++;
    if (strncmp(t, "#version", 8) == 0) return strdup(ov);
    char prefix[4096];
    size_t pos = 0;
    const char *p = orig;
    while (*p && p < orig + 2048) {
        const char *nl = strchr(p, '\n');
        size_t lsz = nl ? (size_t)(nl - p) : strlen(p);
        if (lsz > 8 && strncmp(p, "#define ", 8) == 0) {
            const char *m = p + 8;
            while (*m == ' ' || *m == '\t') m++;
            size_t mlen = 0;
            while (isalnum((unsigned char)m[mlen]) || m[mlen] == '_') mlen++;
            if (mlen > 0 && !has_macro(ov, m, mlen) && pos + lsz + 2 < sizeof(prefix)) {
                memcpy(prefix + pos, p, lsz);
                pos += lsz;
                prefix[pos++] = '\n';
            }
        }
        if (strstr(p, "void main") && nl && p > orig + 256) break;
        if (!nl) break;
        p = nl + 1;
    }
    prefix[pos] = '\0';
    char *res = (char *)malloc(pos + ov_len + 2);
    if (!res) return NULL;
    memcpy(res, prefix, pos);
    memcpy(res + pos, ov, ov_len);
    res[pos + ov_len] = '\0';
    return res;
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

static const char *find_main_def(const char *src) {
    const char *p = src;
    while ((p = strstr(p, "void main")) != NULL) {
        if (p == src || p[-1] == '\n' || p[-1] == '\r' || p[-1] == ' ' || p[-1] == '\t') {
            const char *q = p + 9;
            while (*q == ' ' || *q == '\t') q++;
            if (*q == '(') return p;
        }
        p += 9;
    }
    return NULL;
}

static char *inject_vs_shadow(const char *name, const char *src, size_t len) {
    if (strcmp(name, "vs3DCoreGLSLMaterial.vsh") == 0) {
        const char *needle = "gl_Position = vertex.screenPosition;";
        const char *hit = strstr(src, needle);
        const char *mp = find_main_def(src);
        if (!hit || !mp) return NULL;
        const char *decl =
            "\nuniform highp mat4 uGfxToShadow;\n"
            "uniform lowp float uGfxShadowOn;\n"
            "uniform highp mat4 uGfxToShadowFar;\n"
            "varying highp vec3 vGfxShadowPos;\n"
            "varying highp vec3 vGfxShadowPosFar;\n"
            "varying highp float vGfxFogDist;\n"
            "uniform highp vec3 uGfxCamF;\n"
            "uniform highp vec3 uGfxCamR;\n"
            "uniform highp vec3 uGfxCamU;\n"
            "uniform highp mat3 uGfxNMat;\n"
            "varying highp vec3 vGfxRay;\n"
            "varying mediump vec3 vGfxWNorm;\n";
        const char *add =
            "gl_Position = vertex.screenPosition;\n"
            "  vGfxShadowPos = (uGfxShadowOn > 0.5) ? (uGfxToShadow * vec4(vertex.position, 1.0)).xyz : vec3(-1.0);\n"
            "  vGfxShadowPosFar = (uGfxShadowOn > 0.5) ? (uGfxToShadowFar * vec4(vertex.position, 1.0)).xyz : vec3(-1.0);\n"
            "  vGfxFogDist = max(0.0, gl_Position.w);\n"
            "  vGfxRay = uGfxCamF * gl_Position.w + uGfxCamR * gl_Position.x + uGfxCamU * gl_Position.y;\n"
            "  vGfxWNorm = uGfxNMat * vertex.normal;\n";
        size_t p1 = (size_t)(mp - src), p2 = (size_t)(hit - src);
        size_t dlen = strlen(decl), nlen = strlen(needle), alen = strlen(add);
        char *out = (char *)malloc(len + dlen + alen + 16);
        if (!out) return NULL;
        size_t w = 0;
        memcpy(out + w, src, p1); w += p1;
        memcpy(out + w, decl, dlen); w += dlen;
        memcpy(out + w, src + p1, p2 - p1); w += (p2 - p1);
        memcpy(out + w, add, alen); w += alen;
        memcpy(out + w, src + p2 + nlen, len - (p2 + nlen)); w += len - (p2 + nlen);
        out[w] = '\0';
        return out;
    }
    const char *mp = find_main_def(src);
    if (!mp) return NULL;
    const char *decl =
        "\nuniform highp mat4 uGfxToShadow;\n"
        "uniform lowp float uGfxShadowOn;\n"
        "uniform highp mat4 uGfxToShadowFar;\n"
        "varying highp vec3 vGfxShadowPos;\n"
        "varying highp vec3 vGfxShadowPosFar;\n"
        "varying highp float vGfxFogDist;\n"
        "uniform highp vec3 uGfxCamF;\n"
        "uniform highp vec3 uGfxCamR;\n"
        "uniform highp vec3 uGfxCamU;\n"
        "uniform highp mat3 uGfxNMat;\n"
        "varying highp vec3 vGfxRay;\n"
        "varying mediump vec3 vGfxWNorm;\n";
    const char *ren = "void gfx_orig_main";
    int has_norm = (strstr(src, "vec3 normal;") != NULL || strstr(src, "vec3 normal ") != NULL);
    const char *wrap = has_norm ?
        "\nvoid main()\n{\n"
        "  gfx_orig_main();\n"
        "  vGfxShadowPos = (uGfxShadowOn > 0.5) ? (uGfxToShadow * vec4(position, 1.0)).xyz : vec3(-1.0);\n"
        "  vGfxShadowPosFar = (uGfxShadowOn > 0.5) ? (uGfxToShadowFar * vec4(position, 1.0)).xyz : vec3(-1.0);\n"
        "  vGfxFogDist = max(0.0, gl_Position.w);\n"
        "  vGfxRay = uGfxCamF * gl_Position.w + uGfxCamR * gl_Position.x + uGfxCamU * gl_Position.y;\n"
        "  vGfxWNorm = uGfxNMat * normal;\n"
        "}\n" :
        "\nvoid main()\n{\n"
        "  gfx_orig_main();\n"
        "  vGfxShadowPos = (uGfxShadowOn > 0.5) ? (uGfxToShadow * vec4(position, 1.0)).xyz : vec3(-1.0);\n"
        "  vGfxShadowPosFar = (uGfxShadowOn > 0.5) ? (uGfxToShadowFar * vec4(position, 1.0)).xyz : vec3(-1.0);\n"
        "  vGfxFogDist = max(0.0, gl_Position.w);\n"
        "  vGfxRay = uGfxCamF * gl_Position.w + uGfxCamR * gl_Position.x + uGfxCamU * gl_Position.y;\n"
        "  vGfxWNorm = vec3(0.0);\n"
        "}\n";
    size_t p1 = (size_t)(mp - src);
    size_t dlen = strlen(decl), rlen = strlen(ren), wlen = strlen(wrap);
    char *out = (char *)malloc(len + dlen + rlen + wlen + 16);
    if (!out) return NULL;
    size_t w = 0;
    memcpy(out + w, src, p1); w += p1;
    memcpy(out + w, decl, dlen); w += dlen;
    memcpy(out + w, ren, rlen); w += rlen;
    memcpy(out + w, src + p1 + 9, len - (p1 + 9)); w += len - (p1 + 9);
    memcpy(out + w, wrap, wlen); w += wlen;
    out[w] = '\0';
    return out;
}

static char *prepend_fs_deriv_ext(char *code) {
    if (!code) return NULL;
    if (strstr(code, "#extension GL_OES_standard_derivatives")) return code;
    const char *ext =
        "#ifdef GL_OES_standard_derivatives\n"
        "#extension GL_OES_standard_derivatives : enable\n"
        "#endif\n";
    size_t elen = strlen(ext);
    size_t clen = strlen(code);
    size_t pos = 0, ins = 0;
    while (code[pos]) {
        while (code[pos] == ' ' || code[pos] == '\t' || code[pos] == '\r' || code[pos] == '\n') pos++;
        if (code[pos] == '/' && code[pos + 1] == '/') {
            while (code[pos] && code[pos] != '\n') pos++;
            continue;
        }
        if (code[pos] == '/' && code[pos + 1] == '*') {
            pos += 2;
            while (code[pos] && !(code[pos] == '*' && code[pos + 1] == '/')) pos++;
            if (code[pos]) pos += 2;
            continue;
        }
        break;
    }
    if (strncmp(code + pos, "#version", 8) == 0) {
        const char *nl = strchr(code + pos, '\n');
        ins = nl ? (size_t)(nl - code) + 1 : clen;
    }
    char *res = (char *)malloc(clen + elen + 1);
    if (!res) return code;
    memcpy(res, code, ins);
    memcpy(res + ins, ext, elen);
    memcpy(res + ins + elen, code + ins, clen - ins + 1);
    free(code);
    return res;
}

static char *inject_fs_shadow(const char *src, size_t len) {
    const char *mp = find_main_def(src);
    if (!mp) return NULL;
    const char *decl =
        "\n#ifdef GL_FRAGMENT_PRECISION_HIGH\n"
        "#define GFX_HP highp\n"
        "#else\n"
        "#define GFX_HP mediump\n"
        "#endif\n"
        "uniform sampler2D uGfxShadowMap;\n"
        "uniform sampler2D uGfxShadowMapFar;\n"
        "uniform lowp float uGfxShadowOn;\n"
        "uniform lowp float uGfxShadowFarOn;\n"
        "uniform GFX_HP float uGfxTexel;\n"
        "uniform GFX_HP float uGfxTexelFar;\n"
        "uniform GFX_HP float uGfxBias;\n"
        "uniform GFX_HP float uGfxBiasFar;\n"
        "uniform lowp float uGfxShStr;\n"
        "uniform lowp float uGfxShDbg;\n"
        "uniform lowp float uGfxFogOn;\n"
        "uniform GFX_HP vec3 uGfxFogRange;\n"
        "uniform lowp vec3 uGfxFogColor;\n"
        "uniform GFX_HP float uGfxFogCurve;\n"
        "uniform GFX_HP vec3 uGfxSunDir;\n"
        "uniform lowp vec4 uGfxRtFx;\n"
        "uniform lowp vec4 uGfxReflFx;\n"
        "uniform lowp vec4 uGfxColor;\n"
        "varying GFX_HP vec3 vGfxShadowPos;\n"
        "varying GFX_HP vec3 vGfxShadowPosFar;\n"
        "varying GFX_HP float vGfxFogDist;\n"
        "varying GFX_HP vec3 vGfxRay;\n"
        "varying mediump vec3 vGfxWNorm;\n"
        "GFX_HP float gfxUnpackD(GFX_HP vec2 rg){ return rg.x + rg.y * (1.0 / 255.0); }\n"
        "GFX_HP float gfxTapS(sampler2D smap, GFX_HP vec2 uv, GFX_HP float refD){\n"
        "  GFX_HP float sd = gfxUnpackD(texture2D(smap, uv).xy);\n"
        "  return (refD > sd) ? 0.0 : 1.0;\n"
        "}\n"
        "GFX_HP float gfxBilinS(sampler2D smap, GFX_HP vec2 uv, GFX_HP float refD, GFX_HP float texel){\n"
        "  GFX_HP vec2 p = uv / texel - vec2(0.5);\n"
        "  GFX_HP vec2 f = fract(p);\n"
        "  GFX_HP vec2 b = (floor(p) + vec2(0.5)) * texel;\n"
        "  GFX_HP float t00 = gfxTapS(smap, b, refD);\n"
        "  GFX_HP float t10 = gfxTapS(smap, b + vec2(texel, 0.0), refD);\n"
        "  GFX_HP float t01 = gfxTapS(smap, b + vec2(0.0, texel), refD);\n"
        "  GFX_HP float t11 = gfxTapS(smap, b + vec2(texel, texel), refD);\n"
        "  return mix(mix(t00, t10, f.x), mix(t01, t11, f.x), f.y);\n"
        "}\n"
        "lowp float gfxShadow(){\n"
        "  if (uGfxShadowOn < 0.5) return 1.0;\n"
        "  GFX_HP vec3 sp = vGfxShadowPos;\n"
        "  GFX_HP vec3 spF = vGfxShadowPosFar;\n"
        "  GFX_HP float nBiasMul = 1.85;\n"
        "  mediump float nl2 = dot(vGfxWNorm, vGfxWNorm);\n"
        "  if (nl2 > 1e-4) {\n"
        "    mediump vec3 wn = vGfxWNorm / sqrt(nl2);\n"
        "    GFX_HP float ndl = clamp(dot(wn, uGfxSunDir), 0.0, 1.0);\n"
        "    nBiasMul = 1.05 + 1.35 * (1.0 - ndl);\n"
        "  }\n"
        "  GFX_HP float inN = (sp.x > 0.006 && sp.x < 0.994 && sp.y > 0.006 && sp.y < 0.994 && sp.z > 0.001 && sp.z < 0.999) ? 1.0 : 0.0;\n"
        "  GFX_HP float wN = 0.0;\n"
        "  if (inN > 0.5) {\n"
        "    GFX_HP float ex = min(sp.x, 1.0 - sp.x);\n"
        "    GFX_HP float ey = min(sp.y, 1.0 - sp.y);\n"
        "    wN = smoothstep(0.0, 0.22, min(ex, ey));\n"
        "  }\n"
        "  GFX_HP float farOut = 1.0;\n"
        "  GFX_HP float dFadeF = 1.0 - smoothstep(180.0, 300.0, vGfxFogDist);\n"
        "  if (wN < 0.995 && dFadeF > 0.005 && uGfxShadowFarOn > 0.5 &&\n"
        "      spF.x > 0.008 && spF.x < 0.992 && spF.y > 0.008 && spF.y < 0.992 && spF.z > 0.001 && spF.z < 0.999) {\n"
        "    GFX_HP float rDF = spF.z - (uGfxBiasFar * clamp(nBiasMul, 1.15, 2.60));\n"
        "    GFX_HP float litF = gfxBilinS(uGfxShadowMapFar, spF.xy, rDF, uGfxTexelFar);\n"
        "    GFX_HP float exF = min(spF.x, 1.0 - spF.x);\n"
        "    GFX_HP float eyF = min(spF.y, 1.0 - spF.y);\n"
        "    GFX_HP float wF = smoothstep(0.0, 0.15, min(exF, eyF)) * dFadeF;\n"
        "    farOut = mix(1.0, litF, wF);\n"
        "  }\n"
        "  if (inN < 0.5) return farOut;\n"
        "  GFX_HP float rDN = sp.z - (uGfxBias * nBiasMul);\n"
        "  GFX_HP float oN = uGfxTexel * 0.45;\n"
        "  GFX_HP float litN = (gfxBilinS(uGfxShadowMap, sp.xy + vec2(0.0, oN), rDN, uGfxTexel)\n"
        "                     + gfxBilinS(uGfxShadowMap, sp.xy + vec2(-0.866 * oN, -0.5 * oN), rDN, uGfxTexel)\n"
        "                     + gfxBilinS(uGfxShadowMap, sp.xy + vec2(0.866 * oN, -0.5 * oN), rDN, uGfxTexel)) * 0.333333;\n"
        "  return mix(farOut, litN, wN);\n"
        "}\n";
    const char *ren = "void gfx_orig_main";
    const char *wrap =
        "\nvoid main()\n{\n"
        "  gfx_orig_main();\n"
        "  lowp float gfxs = gfxShadow();\n"
        "  if (uGfxShDbg > 3.5 && uGfxShadowOn > 0.5) {\n"
        "    GFX_HP vec3 sp = vGfxShadowPos;\n"
        "    if (sp.x > 0.004 && sp.x < 0.996 && sp.y > 0.004 && sp.y < 0.996) {\n"
        "      GFX_HP float sd = gfxUnpackD(texture2D(uGfxShadowMap, sp.xy).xy);\n"
        "      GFX_HP float df = sp.z - sd;\n"
        "      lowp vec3 dc = vec3(0.0, 0.85, 0.0);\n"
        "      if (sd > 0.995) dc = vec3(0.0, 0.90, 0.95);\n"
        "      else if (df > 0.015) dc = vec3(0.95, 0.15, 0.15);\n"
        "      else if (df < -0.015) dc = vec3(0.15, 0.35, 0.95);\n"
        "      gl_FragColor.rgb = mix(gl_FragColor.rgb, dc, 0.72);\n"
        "    }\n"
        "  } else if (uGfxShDbg > 2.5 && uGfxShadowOn > 0.5) {\n"
        "    GFX_HP vec3 sp = vGfxShadowPos;\n"
        "    if (sp.x > 0.004 && sp.x < 0.996 && sp.y > 0.004 && sp.y < 0.996) {\n"
        "      GFX_HP float gx = fract(sp.x * 10.0);\n"
        "      GFX_HP float gy = fract(sp.y * 10.0);\n"
        "      lowp float gr = (gx < 0.06 || gy < 0.06) ? 0.25 : 1.0;\n"
        "      lowp vec3 uvz = vec3(sp.x, sp.y, fract(sp.z * 4.0)) * gr;\n"
        "      gl_FragColor.rgb = mix(gl_FragColor.rgb, uvz, 0.72);\n"
        "    }\n"
        "  } else if (uGfxShDbg > 1.5 && uGfxShadowOn > 0.5) {\n"
        "    GFX_HP vec3 sp = vGfxShadowPos;\n"
        "    if (sp.x > 0.004 && sp.x < 0.996 && sp.y > 0.004 && sp.y < 0.996) {\n"
        "      GFX_HP float sd = gfxUnpackD(texture2D(uGfxShadowMap, sp.xy).xy);\n"
        "      gl_FragColor.rgb = vec3(sd, clamp(sp.z, 0.0, 1.0), (sp.z - uGfxBias > sd) ? 0.45 : 0.0);\n"
        "    }\n"
        "  } else if (uGfxShDbg > 0.5 && uGfxShadowOn > 0.5) {\n"
        "    lowp vec3 dcol = mix(vec3(0.20, 0.35, 1.0), vec3(0.85, 1.0, 0.85), gfxs);\n"
        "    gl_FragColor.rgb = mix(gl_FragColor.rgb, dcol, 0.55);\n"
        "  } else {\n"
        "    mediump vec3 baseCol = gl_FragColor.rgb;\n"
        "    mediump float shLum = dot(baseCol, vec3(0.299, 0.587, 0.114));\n"
        "    mediump float shNdlW = 1.0;\n"
        "    mediump float snl2 = dot(vGfxWNorm, vGfxWNorm);\n"
        "    if (snl2 > 1e-4) {\n"
        "      mediump vec3 swn = vGfxWNorm / sqrt(snl2);\n"
        "      mediump float sndl = dot(swn, uGfxSunDir);\n"
        "      shNdlW = mix(0.18, 1.0, smoothstep(-0.08, 0.28, sndl));\n"
        "    }\n"
        "    mediump float shW = mix(0.22, 1.0, smoothstep(0.14, 0.52, shLum)) * shNdlW;\n"
        "    mediump float shEff = uGfxShStr * shW;\n"
        "    mediump float shMul = mix(1.0 - shEff, 1.0, gfxs);\n"
        "    lowp vec3 shTint = mix(vec3(0.95, 0.97, 1.0), vec3(1.0), mix(1.0, gfxs, shW));\n"
        "    mediump vec3 col = baseCol * shMul * shTint;\n"
        "    GFX_HP float sunElev = clamp(uGfxSunDir.z, 0.0, 1.0);\n"
        "    mediump float dayF = smoothstep(0.02, 0.28, sunElev);\n"
        "    GFX_HP float rLen2 = dot(vGfxRay, vGfxRay);\n"
        "    GFX_HP vec3 vDir = (rLen2 > 1e-4) ? (vGfxRay / sqrt(rLen2)) : vec3(0.0, 1.0, 0.0);\n"
        "    GFX_HP float sunDot = clamp(dot(vDir, uGfxSunDir), 0.0, 1.0);\n"
        "    GFX_HP float sd2 = sunDot * sunDot;\n"
        "    GFX_HP float sd4 = sd2 * sd2;\n"
        "    GFX_HP float sd8 = sd4 * sd4;\n"
        "    GFX_HP float mie = sd4 * sunDot * 0.62 + sd8 * sd8 * sd4 * sd2 * 0.38;\n"
        "    if (gl_FragColor.a > 0.004 && (uGfxRtFx.x > 0.005 || uGfxRtFx.w > 0.005)) {\n"
        "      mediump float giStr = uGfxRtFx.x * dayF;\n"
        "      mediump float liftStr = uGfxRtFx.w * dayF;\n"
        "      mediump float nonBlk = smoothstep(0.02, 0.16, shLum);\n"
        "      mediump float liftMask = nonBlk * (1.0 - smoothstep(0.18, 0.50, shLum));\n"
        "      lowp vec3 skyFill = vec3(0.80, 0.89, 1.00);\n"
        "      lowp vec3 grdBounce = vec3(1.00, 0.91, 0.78);\n"
        "      lowp vec3 ambCol = mix(grdBounce, skyFill, clamp(0.45 + vDir.z * 0.35, 0.15, 0.85));\n"
        "      col += ambCol * ((1.0 - gfxs) * giStr * 0.045 * nonBlk);\n"
        "      col += vec3(0.92, 0.94, 0.98) * (liftMask * liftStr * 0.08);\n"
        "      lowp vec3 sunWarm = mix(vec3(1.07, 0.96, 0.84), vec3(1.02, 1.01, 0.98), smoothstep(0.18, 0.70, sunElev));\n"
        "      col *= mix(vec3(1.0), sunWarm, gfxs * giStr * 0.25);\n"
        "    }\n"
        "    if (uGfxReflFx.w > 0.01 && gl_FragColor.a > 0.004) {\n"
        "      mediump float ig = uGfxReflFx.w * dayF;\n"
        "      mediump float gl = dot(col, vec3(0.299, 0.587, 0.114));\n"
        "      mediump float yGreen = clamp(col.g - max(col.r, col.b) * 0.88, 0.0, 1.0);\n"
        "      mediump float gMask = smoothstep(0.02, 0.14, yGreen) * smoothstep(0.06, 0.25, gl);\n"
        "      col = mix(col, mix(vec3(gl), col * vec3(0.94, 0.93, 1.03), 0.80), gMask * ig * 0.45);\n"
        "    }\n"
        "    if (uGfxFogOn > 0.5 && gl_FragColor.a > 0.004) {\n"
        "      GFX_HP float fD = max(0.0, vGfxFogDist - uGfxFogRange.x) * uGfxFogRange.y;\n"
        "      GFX_HP float fL = clamp(fD, 0.0, 1.0);\n"
        "      GFX_HP float fT = (uGfxFogCurve > 0.05) ? (1.0 - exp(-min(fD * uGfxFogCurve, 12.0))) : (fL * fL * (3.0 - 2.0 * fL));\n"
        "      lowp vec3 scatCol = mix(vec3(1.00, 0.68, 0.38), vec3(1.00, 0.92, 0.76), smoothstep(0.15, 0.68, sunElev));\n"
        "      mediump float scatK = clamp(mie * uGfxRtFx.y * dayF * 0.65, 0.0, 0.70);\n"
        "      lowp vec3 fCol = mix(uGfxFogColor, scatCol, scatK);\n"
        "      lowp float fA = clamp(fT * uGfxFogRange.z * gl_FragColor.a, 0.0, 1.0);\n"
        "      col = mix(col, fCol, fA);\n"
        "    }\n"
        "    mediump float grStr = uGfxRtFx.z;\n"
        "    if (grStr > 0.01 && gl_FragColor.a > 0.004) {\n"
        "      mediump vec3 fil = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);\n"
        "      col = mix(col, clamp(fil, 0.0, 1.0), clamp(grStr * 0.45, 0.0, 0.60));\n"
        "    }\n"
        "    if (gl_FragColor.a > 0.004) {\n"
        "      col = max(col, vec3(0.0));\n"
        "      if (abs(uGfxColor.z - 1.0) > 0.01) {\n"
        "        col = pow(max(col, vec3(0.0001)), vec3(1.0 / max(uGfxColor.z, 0.25)));\n"
        "      }\n"
        "      col = (col - 0.5) * uGfxColor.y + 0.5;\n"
        "      col *= uGfxColor.x;\n"
        "      mediump float lSat = dot(col, vec3(0.299, 0.587, 0.114));\n"
        "      col = clamp(mix(vec3(lSat), col, uGfxColor.w), 0.0, 1.0);\n"
        "    }\n"
        "    gl_FragColor.rgb = col;\n"
        "  }\n"
        "}\n";
    size_t p1 = (size_t)(mp - src);
    size_t dlen = strlen(decl), rlen = strlen(ren), wlen = strlen(wrap);
    char *out = (char *)malloc(len + dlen + rlen + wlen + 16);
    if (!out) return NULL;
    size_t w = 0;
    memcpy(out + w, src, p1); w += p1;
    memcpy(out + w, decl, dlen); w += dlen;
    memcpy(out + w, ren, rlen); w += rlen;
    memcpy(out + w, src + p1 + 9, len - (p1 + 9)); w += len - (p1 + 9);
    memcpy(out + w, wrap, wlen); w += wlen;
    out[w] = '\0';
    return prepend_fs_deriv_ext(out);
}

static struct ShRec *sh_slot(GLuint id) {
    for (int i = 0; i < SH_CAP; i++) if (g_sh[i].id == id) return &g_sh[i];
    for (int i = 0; i < SH_CAP; i++) if (g_sh[i].id == 0) return &g_sh[i];
    return &g_sh[id % SH_CAP];
}

static struct ProgRec *prog_slot(GLuint prog) {
    for (int i = 0; i < PROG_CAP; i++) if (g_pc[i].prog == prog) return &g_pc[i];
    for (int i = 0; i < PROG_CAP; i++) if (g_pc[i].prog == 0) {
        memset(&g_pc[i], 0, sizeof(g_pc[i]));
        g_pc[i].prog = prog;
        g_pc[i].loc_time = g_pc[i].loc_mvp = g_pc[i].loc_pos = -1;
        g_pc[i].loc_main_light = g_pc[i].loc_to_sh = g_pc[i].loc_sh_map = -1;
        g_pc[i].loc_sh_on = g_pc[i].loc_sh_texel = g_pc[i].loc_sh_bias = -1;
        g_pc[i].loc_sh_str = g_pc[i].loc_sh_dbg = -1;
        g_pc[i].loc_to_sh_far = g_pc[i].loc_sh_map_far = g_pc[i].loc_sh_far_on = -1;
        g_pc[i].loc_sh_texel_far = g_pc[i].loc_sh_bias_far = -1;
        g_pc[i].loc_fog_on = g_pc[i].loc_fog_range = g_pc[i].loc_fog_col = -1;
        g_pc[i].loc_fog_curve = -1;
        g_pc[i].loc_cam_f = g_pc[i].loc_cam_r = g_pc[i].loc_cam_u = -1;
        g_pc[i].loc_sun_dir = g_pc[i].loc_rt_fx = -1;
        g_pc[i].loc_nmat = g_pc[i].loc_refl_fx = -1;
        g_pc[i].loc_color_fx = -1;
        g_pc[i].has_raw_light = 0;
        return &g_pc[i];
    }
    return &g_pc[prog % PROG_CAP];
}

static void dump_shader(const char *name, const char *src, size_t len) {
    if (!g_cfg_dump) return;
    mkdir(DUMP_DIR, 0755);
    char path[256];
    snprintf(path, sizeof(path), DUMP_DIR "/%s", name);
    if (access(path, F_OK) == 0) return;
    FILE *f = fopen(path, "wb");
    if (f) { fwrite(src, 1, len, f); fclose(f); }
}

static GLuint compile_sh_internal(GLenum type, const char *src) {
    GLuint s = glCreateShader(type);
    if (!s) return 0;
    const GLchar *a[1] = { src };
    init_sys_gl();
    SYS_C(ShaderSource, s, 1, a, NULL);
    SYS_C(CompileShader, s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char buf[384]; buf[0] = '\0';
        glGetShaderInfoLog(s, (GLsizei)sizeof(buf), NULL, buf);
        char msg[460];
        snprintf(msg, sizeof(msg), "depth shader FAIL: %s", buf);
        glog(msg);
        glDeleteShader(s);
        return 0;
    }
    return s;
}

static int init_shadow_gl(void) {
    if (g_sh_init_tried) return g_sh_init_ok;
    g_sh_init_tried = 1;
    const char *dvs =
        "attribute highp vec3 aPos;\n"
        "uniform highp mat4 uLightMVP;\n"
        "varying highp float vDepth;\n"
        "void main(){\n"
        "  highp vec4 p = uLightMVP * vec4(aPos, 1.0);\n"
        "  gl_Position = p;\n"
        "  vDepth = p.z * 0.5 + 0.5;\n"
        "}\n";
    const char *dfs =
        "#ifdef GL_OES_standard_derivatives\n"
        "#extension GL_OES_standard_derivatives : enable\n"
        "#endif\n"
        "#ifdef GL_FRAGMENT_PRECISION_HIGH\n"
        "precision highp float;\n"
        "#else\n"
        "precision mediump float;\n"
        "#endif\n"
        "varying highp float vDepth;\n"
        "void main(){\n"
        "  float dz = 0.0005;\n"
        "#ifdef GL_OES_standard_derivatives\n"
        "  dz = min(abs(dFdx(vDepth)) + abs(dFdy(vDepth)), 0.0025);\n"
        "#endif\n"
        "  float f = clamp(vDepth + dz * 1.25 + 0.00020, 0.0, 0.99998) * 255.0;\n"
        "  float fl = floor(f);\n"
        "  gl_FragColor = vec4(fl * (1.0 / 255.0), f - fl, 0.0, 1.0);\n"
        "}\n";
    GLuint vs = compile_sh_internal(GL_VERTEX_SHADER, dvs);
    GLuint fs = compile_sh_internal(GL_FRAGMENT_SHADER, dfs);
    if (!vs || !fs) {
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
        return 0;
    }
    g_dp_prog = glCreateProgram();
    C_ORIG(AttachShader, g_dp_prog, vs);
    C_ORIG(AttachShader, g_dp_prog, fs);
    glBindAttribLocation(g_dp_prog, 0, "aPos");
    C_ORIG(LinkProgram, g_dp_prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    {
        const char *avs =
            "attribute highp vec3 aPos;\n"
            "attribute mediump vec2 aUV;\n"
            "uniform highp mat4 uLightMVP;\n"
            "varying highp float vDepth;\n"
            "varying mediump vec2 vUV;\n"
            "void main(){\n"
            "  highp vec4 p = uLightMVP * vec4(aPos, 1.0);\n"
            "  gl_Position = p;\n"
            "  vDepth = p.z * 0.5 + 0.5;\n"
            "  vUV = aUV;\n"
            "}\n";
        const char *afs =
            "#ifdef GL_OES_standard_derivatives\n"
            "#extension GL_OES_standard_derivatives : enable\n"
            "#endif\n"
            "#ifdef GL_FRAGMENT_PRECISION_HIGH\n"
            "precision highp float;\n"
            "#else\n"
            "precision mediump float;\n"
            "#endif\n"
            "uniform sampler2D uTex;\n"
            "uniform float uAlphaCut;\n"
            "varying highp float vDepth;\n"
            "varying mediump vec2 vUV;\n"
            "void main(){\n"
            "  if (texture2D(uTex, vUV).a < uAlphaCut) discard;\n"
            "  float dz = 0.0005;\n"
            "#ifdef GL_OES_standard_derivatives\n"
            "  dz = min(abs(dFdx(vDepth)) + abs(dFdy(vDepth)), 0.006);\n"
            "#endif\n"
            "  float f = clamp(vDepth + dz * 1.65 + 0.00028, 0.0, 0.99998) * 255.0;\n"
            "  float fl = floor(f);\n"
            "  gl_FragColor = vec4(fl * (1.0 / 255.0), f - fl, 0.0, 1.0);\n"
            "}\n";
        GLuint av = compile_sh_internal(GL_VERTEX_SHADER, avs);
        GLuint af = compile_sh_internal(GL_FRAGMENT_SHADER, afs);
        if (av && af) {
            g_dp_aprog = glCreateProgram();
            C_ORIG(AttachShader, g_dp_aprog, av);
            C_ORIG(AttachShader, g_dp_aprog, af);
            glBindAttribLocation(g_dp_aprog, 0, "aPos");
            glBindAttribLocation(g_dp_aprog, 1, "aUV");
            C_ORIG(LinkProgram, g_dp_aprog);
            GLint alok = 0;
            glGetProgramiv(g_dp_aprog, GL_LINK_STATUS, &alok);
            if (!alok) {
                glog("alpha depth prog link failed");
                glDeleteProgram(g_dp_aprog);
                g_dp_aprog = 0;
            } else {
                g_dp_aloc_mvp = glGetUniformLocation(g_dp_aprog, "uLightMVP");
                g_dp_aloc_tex = glGetUniformLocation(g_dp_aprog, "uTex");
                g_dp_aloc_cut = glGetUniformLocation(g_dp_aprog, "uAlphaCut");
                char amsg[128];
                snprintf(amsg, sizeof(amsg), "alpha depth prog ready aprog=%u mvp=%d tex=%d cut=%d",
                         g_dp_aprog, g_dp_aloc_mvp, g_dp_aloc_tex, g_dp_aloc_cut);
                glog(amsg);
            }
        }
        if (av) glDeleteShader(av);
        if (af) glDeleteShader(af);
    }
    GLint lok = 0;
    glGetProgramiv(g_dp_prog, GL_LINK_STATUS, &lok);
    if (!lok) {
        glog("depth program link FAIL");
        glDeleteProgram(g_dp_prog); g_dp_prog = 0;
        return 0;
    }
    g_dp_loc_mvp = glGetUniformLocation(g_dp_prog, "uLightMVP");

    GLint prev_tex = 0, prev_fbo = 0, prev_rb = 0;
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &prev_tex);
    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &prev_fbo);
    glGetIntegerv(GL_RENDERBUFFER_BINDING, &prev_rb);

    glGenTextures(1, &g_sh_tex);
    C_ORIG(BindTexture, GL_TEXTURE_2D, g_sh_tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, g_sh_size, g_sh_size, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    glGenRenderbuffers(1, &g_sh_rb);
    glBindRenderbuffer(GL_RENDERBUFFER, g_sh_rb);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, g_sh_size, g_sh_size);

    glGenFramebuffers(1, &g_sh_fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, g_sh_fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, g_sh_tex, 0);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, g_sh_rb);
    GLenum st = glCheckFramebufferStatus(GL_FRAMEBUFFER);

    glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)prev_fbo);
    glBindRenderbuffer(GL_RENDERBUFFER, (GLuint)prev_rb);
    C_ORIG(BindTexture, GL_TEXTURE_2D, (GLuint)prev_tex);

    if (st != GL_FRAMEBUFFER_COMPLETE) {
        char msg[96];
        snprintf(msg, sizeof(msg), "shadow FBO incomplete status=0x%x", (unsigned)st);
        glog(msg);
        return 0;
    }
    if (g_sh_far_on) {
        GLint max_ts = 1024;
        glGetIntegerv(GL_MAX_TEXTURE_SIZE, &max_ts);
        if (g_sh_far_size < 512) g_sh_far_size = 512;
        if (g_sh_far_size > 2048) g_sh_far_size = 2048;
        if (g_sh_far_size > max_ts) g_sh_far_size = max_ts;
        glGenTextures(1, &g_sh_far_tex);
        C_ORIG(BindTexture, GL_TEXTURE_2D, g_sh_far_tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, g_sh_far_size, g_sh_far_size, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

        glGenRenderbuffers(1, &g_sh_far_rb);
        glBindRenderbuffer(GL_RENDERBUFFER, g_sh_far_rb);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, g_sh_far_size, g_sh_far_size);

        glGenFramebuffers(1, &g_sh_far_fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, g_sh_far_fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, g_sh_far_tex, 0);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, g_sh_far_rb);
        GLenum fst = glCheckFramebufferStatus(GL_FRAMEBUFFER);

        glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)prev_fbo);
        glBindRenderbuffer(GL_RENDERBUFFER, (GLuint)prev_rb);
        C_ORIG(BindTexture, GL_TEXTURE_2D, (GLuint)prev_tex);

        if (fst != GL_FRAMEBUFFER_COMPLETE) {
            char fmsg[96];
            snprintf(fmsg, sizeof(fmsg), "shadow FAR FBO incomplete status=0x%x", (unsigned)fst);
            glog(fmsg);
            g_sh_far_on = 0;
        } else {
            char fmsg[128];
            snprintf(fmsg, sizeof(fmsg), "shadow FAR FBO ready %dx%d rng=%.0f dep=%.0f foc=%.2f",
                     g_sh_far_size, g_sh_far_size, g_sh_far_range, g_sh_far_depth, g_sh_far_focus);
            glog(fmsg);
        }
    }
    {
        while (glGetError() != GL_NO_ERROR) {}
        const char *gv = (const char *)glGetString(GL_VERSION);
        const char *gr = (const char *)glGetString(GL_RENDERER);
        const char *ge = (const char *)glGetString(GL_EXTENSIONS);
        GLint smp = 0, max_ts = 0;
        glGetIntegerv(GL_SAMPLES, &smp);
        glGetIntegerv(GL_MAX_TEXTURE_SIZE, &max_ts);
        char pmsg[320];
        snprintf(pmsg, sizeof(pmsg), "def-probe ver=[%s] ren=[%s] samples=%d max_ts=%d",
                 gv ? gv : "null", gr ? gr : "null", (int)smp, (int)max_ts);
        glog(pmsg);
        if (ge) {
            snprintf(pmsg, sizeof(pmsg),
                     "def-probe ext dtex=%d pds=%d deriv=%d d24=%d d32=%d hflt=%d flt=%d disc=%d msrt=%d",
                     strstr(ge, "GL_OES_depth_texture") != NULL,
                     strstr(ge, "GL_OES_packed_depth_stencil") != NULL,
                     strstr(ge, "GL_OES_standard_derivatives") != NULL,
                     strstr(ge, "GL_OES_depth24") != NULL,
                     strstr(ge, "GL_OES_depth32") != NULL,
                     strstr(ge, "GL_OES_texture_half_float") != NULL,
                     strstr(ge, "GL_OES_texture_float") != NULL,
                     strstr(ge, "GL_EXT_discard_framebuffer") != NULL,
                     strstr(ge, "GL_EXT_multisampled_render_to_texture") != NULL);
            glog(pmsg);
        }
        GLint p_fbo = 0, p_act = GL_TEXTURE0, p_tex = 0;
        glGetIntegerv(GL_FRAMEBUFFER_BINDING, &p_fbo);
        glGetIntegerv(GL_ACTIVE_TEXTURE, &p_act);
        glActiveTexture(GL_TEXTURE0);
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &p_tex);

        GLuint tc = 0, tf = 0;
        glGenTextures(1, &tc);
        glGenFramebuffers(1, &tf);
        C_ORIG(BindTexture, GL_TEXTURE_2D, tc);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 256, 256, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);

        const struct {
            const char *name;
            GLint ifmt;
            GLenum fmt;
            GLenum type;
            int stencil;
        } dt_tests[6] = {
            { "u32",       (GLint)GL_DEPTH_COMPONENT, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT,   0 },
            { "u16",       (GLint)GL_DEPTH_COMPONENT, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, 0 },
            { "d24_es3",   0x81A6,                    GL_DEPTH_COMPONENT, GL_UNSIGNED_INT,   0 },
            { "d16_es3",   0x81A5,                    GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, 0 },
            { "d24s8_es3", 0x88F0,                    0x84F9,             0x84FA,            1 },
            { "d24s8_oes", 0x84F9,                    0x84F9,             0x84FA,            1 },
        };
        for (int ti = 0; ti < 6; ti++) {
            while (glGetError() != GL_NO_ERROR) {}
            GLuint td = 0;
            glGenTextures(1, &td);
            C_ORIG(BindTexture, GL_TEXTURE_2D, td);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            glTexImage2D(GL_TEXTURE_2D, 0, dt_tests[ti].ifmt, 256, 256, 0,
                         dt_tests[ti].fmt, dt_tests[ti].type, NULL);
            GLenum te = glGetError();
            glBindFramebuffer(GL_FRAMEBUFFER, tf);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tc, 0);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, td, 0);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_TEXTURE_2D,
                                   dt_tests[ti].stencil ? td : 0, 0);
            GLenum st_col = glCheckFramebufferStatus(GL_FRAMEBUFFER);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0);
            GLenum st_donly = glCheckFramebufferStatus(GL_FRAMEBUFFER);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, 0, 0);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_TEXTURE_2D, 0, 0);
            glDeleteTextures(1, &td);
            while (glGetError() != GL_NO_ERROR) {}
            snprintf(pmsg, sizeof(pmsg), "def-probe fbo %s tex_err=0x%x col=0x%x donly=0x%x",
                     dt_tests[ti].name, (unsigned)te, (unsigned)st_col, (unsigned)st_donly);
            glog(pmsg);
        }

        glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)p_fbo);
        C_ORIG(BindTexture, GL_TEXTURE_2D, (GLuint)p_tex);
        glActiveTexture((GLenum)p_act);
        glDeleteFramebuffers(1, &tf);
        glDeleteTextures(1, &tc);
        while (glGetError() != GL_NO_ERROR) {}
    }
    build_light_mat();
    g_sh_init_ok = 1;
    char msg[128];
    snprintf(msg, sizeof(msg), "shadow FBO ready %dx%d dp_prog=%u mvp_loc=%d",
             g_sh_size, g_sh_size, g_dp_prog, g_dp_loc_mvp);
    glog(msg);
    return 1;
}

static float med3(float a, float b, float c) {
    if (a > b) { float t = a; a = b; b = t; }
    if (b > c) { float t = b; b = c; c = t; }
    return a > b ? a : b;
}

#define PREV_CAP 4096
#define PREV_BK  1024
struct PrevRec {
    GLuint vbo, ebo;
    GLsizei count;
    GLint first;
    const void *indices;
    const void *pos_ptr;
    int role;
    float org[3];
    float camrel[16];
    int next;
};
static struct PrevRec g_prev[PREV_CAP];
static int g_prev_bk[PREV_BK];
static int g_prev_cnt = 0;
static int g_prev_ready = 0;
static struct PrevRec g_prev_far[PREV_CAP];
static int g_prev_far_bk[PREV_BK];
static int g_prev_far_cnt = 0;
static int g_prev_far_ready = 0;
static float g_dp_smp[64][3];
static int g_dp_smp_cnt = 0;
static uint32_t g_st_odp_hit = 0, g_st_odp_miss = 0;
static uint32_t g_st_odp_fhit = 0, g_st_odp_fmiss = 0;
static float g_st_odp_maxd = 0.0f;
static float g_st_odp_maxdr = 0.0f;
static int g_cam_lag_logs = 0;
static int g_wld_cam_logs = 0;

static uint32_t prev_hash(GLuint vbo, GLuint ebo, GLsizei count, GLint first,
                          const void *indices, const void *pos_ptr, int role) {
    uint32_t h = vbo * 2654435761u ^ ebo * 2246822519u ^ (uint32_t)count * 3266489917u;
    h ^= (uint32_t)first * 668265263u ^ (uint32_t)(uintptr_t)indices ^ (uint32_t)(uintptr_t)pos_ptr;
    h ^= (uint32_t)role * 1597334677u;
    h ^= h >> 16;
    return h & (PREV_BK - 1);
}

static void build_prev_table(struct PrevRec *dst, int *bk, int *cnt_out, int *rdy_out) {
    int cnt = 0;
    for (int k = 0; k < PREV_BK; k++) bk[k] = -1;
    for (int i = 0; i < g_rec_cnt && cnt < PREV_CAP; i++) {
        const struct DrawRec *r = &g_rec[i];
        if (!r->valid) continue;
        uint32_t h = prev_hash(r->vbo, r->ebo, r->count, r->first, r->indices, r->pos_ptr, r->role);
        int p = cnt++;
        dst[p].vbo = r->vbo;
        dst[p].ebo = r->ebo;
        dst[p].count = r->count;
        dst[p].first = r->first;
        dst[p].indices = r->indices;
        dst[p].pos_ptr = r->pos_ptr;
        dst[p].role = r->role;
        dst[p].org[0] = r->camrel_org[0];
        dst[p].org[1] = r->camrel_org[1];
        dst[p].org[2] = r->camrel_org[2];
        memcpy(dst[p].camrel, r->camrel, sizeof(dst[p].camrel));
        dst[p].next = bk[h];
        bk[h] = p;
    }
    *cnt_out = cnt;
    *rdy_out = (cnt > 0);
}

static const struct PrevRec *lookup_prev_rec_ex(
    const struct PrevRec *tbl, const int *bk, int ready,
    GLsizei count, GLint first, const void *indices,
    GLuint vbo, GLuint ebo, const void *pos_ptr, int role,
    const float org_now[3], const float cr_now[16],
    const float *hint_dp, int strict_dup,
    float out_dp[3], float *out_dr, int *out_mcnt) {
    if (out_mcnt) *out_mcnt = 0;
    if (!ready) return NULL;
    uint32_t h = prev_hash(vbo, ebo, count, first, indices, pos_ptr, role);
    const struct PrevRec *best = NULL;
    int m_cnt = 0;
    float best_d2 = 1e30f, second_d2 = 1e30f;
    float bdx = 0.0f, bdy = 0.0f, bdz = 0.0f;
    float hx = hint_dp ? hint_dp[0] : 0.0f;
    float hy = hint_dp ? hint_dp[1] : 0.0f;
    float hz = hint_dp ? hint_dp[2] : 0.0f;
    for (int p = bk[h]; p >= 0; p = tbl[p].next) {
        const struct PrevRec *q = &tbl[p];
        if (q->role != role || q->vbo != vbo || q->ebo != ebo || q->count != count ||
            q->first != first || q->indices != indices || q->pos_ptr != pos_ptr) continue;
        m_cnt++;
        float dx = q->org[0] - org_now[0];
        float dy = q->org[1] - org_now[1];
        float dz = q->org[2] - org_now[2];
        float ex = dx - hx, ey = dy - hy, ez = dz - hz;
        float d2 = ex * ex + ey * ey + ez * ez;
        if (d2 < best_d2) {
            second_d2 = best_d2;
            best_d2 = d2;
            best = q;
            bdx = dx; bdy = dy; bdz = dz;
        } else if (d2 < second_d2) {
            second_d2 = d2;
        }
    }
    if (out_mcnt) *out_mcnt = m_cnt;
    if (!best) return NULL;
    if (strict_dup && m_cnt > 1) return NULL;
    float real_d2 = bdx * bdx + bdy * bdy + bdz * bdz;
    if (real_d2 > 256.0f) return NULL;
    if (m_cnt > 1) {
        if (!hint_dp) return NULL;
        if (best_d2 > 2.25f) return NULL;
        if (second_d2 < best_d2 * 4.0f + 0.25f) return NULL;
    }
    float col_sc = gf_abs(cr_now[0]) + gf_abs(cr_now[1]) + gf_abs(cr_now[2]);
    if (col_sc < 1.0f) col_sc = 1.0f;
    float dr = 0.0f;
    for (int c = 0; c < 3; c++) {
        for (int r = 0; r < 3; r++) {
            float d = gf_abs(best->camrel[c * 4 + r] - cr_now[c * 4 + r]) / col_sc;
            if (d > dr) dr = d;
        }
    }
    if (dr > ((m_cnt == 1) ? 0.06f : 0.03f)) return NULL;
    if (out_dp) { out_dp[0] = bdx; out_dp[1] = bdy; out_dp[2] = bdz; }
    if (out_dr) *out_dr = dr;
    return best;
}

static const struct PrevRec *lookup_prev_rec(
    const struct PrevRec *tbl, const int *bk, int ready,
    GLsizei count, GLint first, const void *indices,
    GLuint vbo, GLuint ebo, const void *pos_ptr, int role,
    const float org_now[3], const float cr_now[16],
    float out_dp[3], float *out_dr) {
    return lookup_prev_rec_ex(tbl, bk, ready, count, first, indices,
                              vbo, ebo, pos_ptr, role, org_now, cr_now,
                              NULL, 1, out_dp, out_dr, NULL);
}

static int find_wref_id(const struct DrawRec *r);
static struct CamBasis g_wld_cam;
static int g_wld_cam_ok = 0;
static uint32_t g_wld_cam_f = 0;
static struct CamBasis g_sky_last_cb;
static int g_sky_last_ok = 0;
static float g_sky_wld_dr = 0.0f;
static int g_sky_vec_logs = 0;
static struct CamBasis g_lcam_cand_cb;
static int g_lcam_cand_ok = 0;
static int g_lcam_cand_wid = -1;
static int g_lcam_cand_wid2 = -1;
static int g_lcam_cand_cnt = 0;

static int update_dp_mode(void) {
    int n = g_dp_smp_cnt;
    if (n <= 0) { g_dp_vel[0] = g_dp_vel[1] = g_dp_vel[2] = 0.0f; return 0; }
    int best_c = 0, best_i = 0;
    for (int i = 0; i < n; i++) {
        int c = 0;
        for (int j = 0; j < n; j++) {
            float dx = g_dp_smp[i][0] - g_dp_smp[j][0];
            float dy = g_dp_smp[i][1] - g_dp_smp[j][1];
            float dz = g_dp_smp[i][2] - g_dp_smp[j][2];
            if (dx * dx + dy * dy + dz * dz < 0.09f) c++;
        }
        if (c > best_c) { best_c = c; best_i = i; }
    }
    if (best_c < 2) { g_dp_vel[0] = g_dp_vel[1] = g_dp_vel[2] = 0.0f; return 0; }
    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    int cnt = 0;
    for (int j = 0; j < n; j++) {
        float dx = g_dp_smp[best_i][0] - g_dp_smp[j][0];
        float dy = g_dp_smp[best_i][1] - g_dp_smp[j][1];
        float dz = g_dp_smp[best_i][2] - g_dp_smp[j][2];
        if (dx * dx + dy * dy + dz * dz < 0.09f) {
            sx += g_dp_smp[j][0]; sy += g_dp_smp[j][1]; sz += g_dp_smp[j][2]; cnt++;
        }
    }
    if (cnt > 0) { g_dp_vel[0] = sx / cnt; g_dp_vel[1] = sy / cnt; g_dp_vel[2] = sz / cnt; return 1; }
    return 0;
}

static void build_anchors(void) {
    build_prev_table(g_prev, g_prev_bk, &g_prev_cnt, &g_prev_ready);
    g_anc_cnt = 0;
    for (int pass = 0; pass < 3 && g_anc_cnt < ANC_CAP; pass++) {
        if (pass == 2 && g_anc_cnt >= 4) break;
        int checked = 0;
        for (int i = 0; i < g_rec_cnt && g_anc_cnt < ANC_CAP && checked < 160; i++) {
            const struct DrawRec *r = &g_rec[i];
            if (!r->valid || r->role != ROLE_WORLD || r->count < (pass == 2 ? 60 : 30)) continue;
            float ox = r->camrel_org[0], oy = r->camrel_org[1], oz = r->camrel_org[2];
            float d2 = ox * ox + oy * oy + oz * oz;
            int wid = find_wref_id(r);
            if (pass == 0 && (wid < 0 || d2 < 625.0f)) continue;
            if (pass == 1 && wid < 0) continue;
            if (pass == 2 && d2 < 1600.0f) continue;
            checked++;
            int dup = 0;
            for (int k = 0; k < g_anc_cnt; k++) {
                const struct AncRec *ak = &g_anc[k];
                if (ak->vbo == r->vbo && ak->ebo == r->ebo && ak->count == r->count &&
                    ak->first == r->first && ak->indices == r->indices && ak->pos_ptr == r->pos_ptr) {
                    dup = 1; break;
                }
                if (pass == 0 && r->vbo != 0 && ak->vbo == r->vbo) { dup = 1; break; }
            }
            if (dup) continue;
            for (int j = 0; j < g_rec_cnt; j++) {
                if (j == i || !g_rec[j].valid) continue;
                const struct DrawRec *q = &g_rec[j];
                if (q->vbo == r->vbo && q->ebo == r->ebo && q->count == r->count &&
                    q->first == r->first && q->indices == r->indices && q->pos_ptr == r->pos_ptr) {
                    dup = 1; break;
                }
            }
            if (dup) continue;
            struct AncRec *a = &g_anc[g_anc_cnt++];
            a->vbo = r->vbo; a->ebo = r->ebo; a->count = r->count;
            a->first = r->first; a->indices = r->indices; a->pos_ptr = r->pos_ptr;
            a->org[0] = ox; a->org[1] = oy; a->org[2] = oz;
        }
    }
}

static int update_dp(GLsizei count, GLint first, const void *indices,
                     GLuint vbo, GLuint ebo, const void *pos_ptr, const float org_now[3]) {
    if (!g_sh_dp_on || g_dp_locked || g_anc_cnt <= 0 || count < 30) return 0;
    for (int i = 0; i < g_anc_cnt; i++) {
        const struct AncRec *a = &g_anc[i];
        if (a->vbo == vbo && a->ebo == ebo && a->count == count &&
            a->first == first && a->indices == indices && a->pos_ptr == pos_ptr) {
            float dx = a->org[0] - org_now[0];
            float dy = a->org[1] - org_now[1];
            float dz = a->org[2] - org_now[2];
            if (dx * dx + dy * dy + dz * dz > 400.0f) return 0;
            g_dp_cand[g_dp_cand_cnt][0] = dx;
            g_dp_cand[g_dp_cand_cnt][1] = dy;
            g_dp_cand[g_dp_cand_cnt][2] = dz;
            g_dp_cand_cnt++;
            if (g_dp_cand_cnt == 1) {
                g_sh_dp[0] = dx; g_sh_dp[1] = dy; g_sh_dp[2] = dz;
            } else if (g_dp_cand_cnt == 2) {
                if (gf_abs(g_dp_cand[0][0] - dx) < 2.0f &&
                    gf_abs(g_dp_cand[0][1] - dy) < 2.0f &&
                    gf_abs(g_dp_cand[0][2] - dz) < 2.0f) {
                    g_sh_dp[0] = 0.5f * (g_dp_cand[0][0] + dx);
                    g_sh_dp[1] = 0.5f * (g_dp_cand[0][1] + dy);
                    g_sh_dp[2] = 0.5f * (g_dp_cand[0][2] + dz);
                }
            } else {
                if (gf_abs(g_dp_cand[0][0] - dx) < 2.0f && gf_abs(g_dp_cand[0][1] - dy) < 2.0f && gf_abs(g_dp_cand[0][2] - dz) < 2.0f &&
                    gf_abs(g_dp_cand[1][0] - dx) < 2.0f && gf_abs(g_dp_cand[1][1] - dy) < 2.0f && gf_abs(g_dp_cand[1][2] - dz) < 2.0f) {
                    g_sh_dp[0] = med3(g_dp_cand[0][0], g_dp_cand[1][0], g_dp_cand[2][0]);
                    g_sh_dp[1] = med3(g_dp_cand[0][1], g_dp_cand[1][1], g_dp_cand[2][1]);
                    g_sh_dp[2] = med3(g_dp_cand[0][2], g_dp_cand[1][2], g_dp_cand[2][2]);
                    g_dp_locked = 1;
                } else {
                    g_dp_cand_cnt = 0;
                }
            }
            return 1;
        }
    }
    return 0;
}

static float eff_sh_bias_ex(float range, float depth, int sz_px, float scale_mul) {
    float sz = gf_clamp(gf_abs(g_sun_dir[2]), 0.06f, 1.0f);
    float s2 = gf_clamp(1.0f - sz * sz, 0.0f, 1.0f);
    float r = (s2 > 1e-6f) ? gf_sqrt(s2) : 0.0f;
    float tan_th = gf_clamp(r / sz, 0.0f, 4.5f);
    float texel_w = (2.0f * range) / (float)(sz_px > 0 ? sz_px : 1024);
    int is_far = (range > 150.0f);
    float slope_m = is_far ? texel_w * (1.20f + 0.85f * tan_th)
                           : texel_w * (0.65f + 0.40f * tan_th);
    float pad_m = is_far ? g_sh_bias * 120.0f : g_sh_bias * 40.0f;
    float dep = (depth > 1.0f) ? depth : 220.0f;
    float bscale = gf_clamp(g_sh_bias_scale, 0.05f, 4.0f) * scale_mul;
    float cap = is_far ? 0.035f : 0.012f;
    float min_b = is_far ? 0.0018f : 0.00040f;
    return gf_clamp(((slope_m + pad_m) * bscale) / dep, min_b, cap);
}
static float eff_sh_bias(void) {
    return eff_sh_bias_ex(g_sh_range, g_sh_depth, g_sh_size, 1.0f);
}
static float eff_sh_bias_far(void) {
    return eff_sh_bias_ex(g_sh_far_range, g_sh_far_depth, g_sh_far_size, 1.25f);
}

static void apply_live_sun(void) {
    if (g_sh_sun_auto && g_live_sun_valid) {
        float raw[3] = { g_live_sun[0], g_live_sun[1], g_live_sun[2] };
        if (gf_norm3(raw) > 1e-4f) {
            float s[3] = { raw[0], raw[1], raw[2] };
            int flipped = 0;
            if (g_sh_sun_flip) { s[0] = -s[0]; s[1] = -s[1]; s[2] = -s[2]; flipped = 1; }
            if (g_sh_auto_flip_neg && s[2] < -0.02f) {
                s[0] = -s[0]; s[1] = -s[1]; s[2] = -s[2];
                flipped ^= 1;
            }
            float eff_str = g_sh_str;
            if (s[2] < 0.15f) {
                float t = gf_clamp((s[2] - 0.02f) / 0.13f, 0.0f, 1.0f);
                eff_str = g_sh_str * (0.25f + 0.75f * t);
            }
            g_eff_sh_str = eff_str;
            if (s[2] > 0.02f) {
                float use_s[3] = { s[0], s[1], s[2] };
                if (use_s[2] < 0.06f) { use_s[2] = 0.06f; gf_norm3(use_s); }
                if (gf_dot3(use_s, g_sun_dir) < 0.99985f ||
                    gf_abs(use_s[0] - g_sun_dir[0]) + gf_abs(use_s[1] - g_sun_dir[1]) + gf_abs(use_s[2] - g_sun_dir[2]) > 0.003f) {
                    g_sun_dir[0] = use_s[0];
                    g_sun_dir[1] = use_s[1];
                    g_sun_dir[2] = use_s[2];
                    build_light_mat();
                }
            }
            if (g_sun_log_cnt < 120 && gf_dot3(raw, g_last_log_sun) < 0.9985f) {
                g_last_log_sun[0] = raw[0]; g_last_log_sun[1] = raw[1]; g_last_log_sun[2] = raw[2];
                g_sun_log_cnt++;
                char smsg[220];
                snprintf(smsg, sizeof(smsg),
                         "sun-time raw=(%.3f,%.3f,%.3f) flip=%d use=(%.3f,%.3f,%.3f) str=%.2f bias=%.4f",
                         raw[0], raw[1], raw[2], flipped, g_sun_dir[0], g_sun_dir[1], g_sun_dir[2],
                         g_eff_sh_str, eff_sh_bias());
                glog(smsg);
            }
        }
    } else {
        g_eff_sh_str = g_sh_str;
    }
}

static float gf_snap_step(float v, float step) {
    if (step <= 1e-5f) return v;
    float q = v / step;
    if (q > 1e6f || q < -1e6f) return v;
    return (float)(int)(q >= 0.0f ? q + 0.5f : q - 0.5f) * step;
}

static void update_box_center_ex(float out_c[3], float focus, float range, int sz_px) {
    if (focus > 0.001f && g_cam_valid) {
        float fd = focus * range;
        out_c[0] = g_cam.f[0] * fd;
        out_c[1] = g_cam.f[1] * fd;
        out_c[2] = g_cam.f[2] * fd;
        float s[3] = { g_sun_dir[0], g_sun_dir[1], g_sun_dir[2] };
        if (gf_norm3(s) > 1e-4f) {
            float up[3] = { 0.0f, 0.0f, 1.0f };
            if (gf_abs(s[2]) > 0.95f) { up[1] = 1.0f; up[2] = 0.0f; }
            float lx[3], ly[3];
            gf_cross3(lx, up, s); gf_norm3(lx);
            gf_cross3(ly, s, lx); gf_norm3(ly);
            float tw = (2.0f * range) / (float)(sz_px > 0 ? sz_px : 1024);
            float cx = gf_snap_step(gf_dot3(out_c, lx), tw);
            float cy = gf_snap_step(gf_dot3(out_c, ly), tw);
            float cz = gf_dot3(out_c, s);
            out_c[0] = lx[0] * cx + ly[0] * cy + s[0] * cz;
            out_c[1] = lx[1] * cx + ly[1] * cy + s[1] * cz;
            out_c[2] = lx[2] * cx + ly[2] * cy + s[2] * cz;
        }
    } else {
        out_c[0] = out_c[1] = out_c[2] = 0.0f;
    }
}
static void update_box_center(void) {
    update_box_center_ex(g_sh_center, g_sh_focus, g_sh_range, g_sh_size);
    update_box_center_ex(g_sh_center_far, g_sh_far_focus, g_sh_far_range, g_sh_far_size);
}

static uint32_t draw_shadow_records(const float center[3], const float lmat[16],
                                    uint32_t *al_play_out, uint32_t *al_cut_out, uint32_t *al_nocut_out) {
    int cur_dp_a = 0;
    int cur_cull = g_sh_cull ? 1 : 0;
    C_ORIG(UseProgram, g_dp_prog);
    C_ORIG(EnableVertexAttribArray, 0);
    C_ORIG(DisableVertexAttribArray, 1);
    if (cur_cull) { glEnable(GL_CULL_FACE); glCullFace(GL_BACK); }
    else { glDisable(GL_CULL_FACE); }

    uint32_t played = 0, al_play = 0, al_cut = 0, al_nocut = 0;
    for (int i = 0; i < g_rec_cnt; i++) {
        struct DrawRec *r = &g_rec[i];
        if (!r->valid) continue;
        if (g_sh_cull) {
            int want_cull = (r->role == ROLE_ALPHA) ? 0 : 1;
            if (want_cull != cur_cull) {
                cur_cull = want_cull;
                if (want_cull) { glEnable(GL_CULL_FACE); glCullFace(GL_BACK); }
                else { glDisable(GL_CULL_FACE); }
            }
        }
        int use_cut = (r->role == ROLE_ALPHA && g_dp_aprog && g_sh_alpha_cut > 0.005f &&
                       r->has_uv && r->uv_vbo != 0 && r->tex0 != 0);
        if (r->role == ROLE_ALPHA && !use_cut && g_sh_skip_alpha_nocut) continue;
        if (use_cut != cur_dp_a) {
            cur_dp_a = use_cut;
            if (use_cut) {
                C_ORIG(UseProgram, g_dp_aprog);
                C_ORIG(EnableVertexAttribArray, 1);
                if (g_dp_aloc_tex >= 0) C_ORIG(Uniform1i, g_dp_aloc_tex, 0);
                if (g_dp_aloc_cut >= 0) C_ORIG(Uniform1f, g_dp_aloc_cut, g_sh_alpha_cut);
            } else {
                C_ORIG(DisableVertexAttribArray, 1);
                C_ORIG(UseProgram, g_dp_prog);
            }
        }
        C_ORIG(BindBuffer, GL_ARRAY_BUFFER, r->vbo);
        C_ORIG(VertexAttribPointer, 0, r->pos_size, r->pos_type, r->pos_norm, r->pos_stride, r->pos_ptr);
        if (use_cut) {
            if (r->uv_vbo != r->vbo) C_ORIG(BindBuffer, GL_ARRAY_BUFFER, r->uv_vbo);
            C_ORIG(VertexAttribPointer, 1, r->uv_size, r->uv_type, r->uv_norm, r->uv_stride, r->uv_ptr);
            C_ORIG(ActiveTexture, GL_TEXTURE0);
            C_ORIG(BindTexture, GL_TEXTURE_2D, r->tex0);
        }
        float cr_s[16], ts_s[16];
        memcpy(cr_s, r->camrel, sizeof(cr_s));
        cr_s[12] -= center[0];
        cr_s[13] -= center[1];
        cr_s[14] -= center[2];
        mat4_mul(ts_s, lmat, cr_s);
        to_shadow_to_lmvp(ts_s, r->light_mvp);
        SYS_C(UniformMatrix4fv, use_cut ? g_dp_aloc_mvp : g_dp_loc_mvp, 1, GL_FALSE, r->light_mvp);
        if (r->indexed) {
            C_ORIG(BindBuffer, GL_ELEMENT_ARRAY_BUFFER, r->ebo);
            C_ORIG(DrawElements, r->mode, r->count, r->type, r->indices);
        } else {
            C_ORIG(DrawArrays, r->mode, r->first, r->count);
        }
        if (r->role == ROLE_ALPHA) {
            al_play++;
            if (use_cut) al_cut++; else al_nocut++;
        }
        played++;
    }
    if (cur_dp_a) C_ORIG(DisableVertexAttribArray, 1);
    if (al_play_out) *al_play_out = al_play;
    if (al_cut_out) *al_cut_out = al_cut;
    if (al_nocut_out) *al_nocut_out = al_nocut;
    return played;
}

#define WREF_CAP 128
#define WCAM_MAX 512
struct WRefRec {
    GLuint vbo, ebo;
    GLsizei count;
    GLint first;
    const void *indices;
    const void *pos_ptr;
    uint32_t last_seen;
};
struct WCamCand {
    struct CamBasis cb;
    float org[3];
    float dr_sky;
    int wid;
};
static struct WRefRec g_wref[WREF_CAP];
static int g_wref_cnt = 0;
static struct WCamCand g_wcand[WCAM_MAX];
static int g_uniq_bk[PREV_BK];
static int g_uniq_next[PREV_CAP];
static int g_wld_miss_logs = 0;

static float cam_rot_diff(const struct CamBasis *a, const struct CamBasis *b) {
    float d = 0.0f, t;
    for (int i = 0; i < 3; i++) {
        t = gf_abs(a->r[i] - b->r[i]); if (t > d) d = t;
        t = gf_abs(a->u[i] - b->u[i]); if (t > d) d = t;
        t = gf_abs(a->f[i] - b->f[i]); if (t > d) d = t;
    }
    return d;
}

static int popcnt64(uint64_t x) {
    int c = 0;
    while (x) { x &= (x - 1ULL); c++; }
    return c;
}

static int find_wref_id(const struct DrawRec *r) {
    for (int i = 0; i < g_wref_cnt; i++) {
        if (g_wref[i].vbo == r->vbo && g_wref[i].ebo == r->ebo &&
            g_wref[i].count == r->count && g_wref[i].first == r->first &&
            g_wref[i].indices == r->indices && g_wref[i].pos_ptr == r->pos_ptr)
            return i;
    }
    return -1;
}

static int is_uniq_fast(int idx) {
    if (idx < 0 || idx >= PREV_CAP) return 0;
    const struct DrawRec *r = &g_rec[idx];
    uint32_t h = prev_hash(r->vbo, r->ebo, r->count, r->first, r->indices, r->pos_ptr, r->role);
    for (int j = g_uniq_bk[h]; j >= 0; j = g_uniq_next[j]) {
        if (j == idx || !g_rec[j].valid) continue;
        const struct DrawRec *q = &g_rec[j];
        if (q->role == r->role && q->vbo == r->vbo && q->ebo == r->ebo &&
            q->count == r->count && q->first == r->first &&
            q->indices == r->indices && q->pos_ptr == r->pos_ptr)
            return 0;
    }
    return 1;
}

static void add_wref(const struct DrawRec *r) {
    int id = find_wref_id(r);
    if (id >= 0) {
        g_wref[id].last_seen = g_frame_id;
        return;
    }
    if (g_wref_cnt < WREF_CAP) {
        id = g_wref_cnt++;
    } else if (r->count >= 90) {
        uint32_t oldest_age = 15u;
        for (int i = 0; i < WREF_CAP; i++) {
            uint32_t age = g_frame_id - g_wref[i].last_seen;
            if (age > oldest_age) { oldest_age = age; id = i; }
        }
        if (id < 0) return;
    } else {
        return;
    }
    g_wref[id].vbo = r->vbo;
    g_wref[id].ebo = r->ebo;
    g_wref[id].count = r->count;
    g_wref[id].first = r->first;
    g_wref[id].indices = r->indices;
    g_wref[id].pos_ptr = r->pos_ptr;
    g_wref[id].last_seen = g_frame_id;
}

static void recompute_dp_vel_clean(void) {
    if (!g_sh_obj_dp || !g_prev_ready) return;
    g_dp_smp_cnt = 0;
    for (int i = 0; i < g_rec_cnt && g_dp_smp_cnt < 64; i++) {
        const struct DrawRec *r = &g_rec[i];
        if (!r->valid || r->role != ROLE_WORLD) continue;
        float dp[3] = {0.0f, 0.0f, 0.0f};
        float dr = 0.0f;
        const struct PrevRec *q = lookup_prev_rec_ex(
            g_prev, g_prev_bk, g_prev_ready,
            r->count, r->first, r->indices, r->vbo, r->ebo, r->pos_ptr, r->role,
            r->camrel_org, r->camrel, NULL, 1, dp, &dr, NULL);
        if (!q || dr > 0.003f) continue;
        if (gf_abs(dp[0]) < 6.0f && gf_abs(dp[1]) < 6.0f && gf_abs(dp[2]) < 6.0f) {
            g_dp_smp[g_dp_smp_cnt][0] = dp[0];
            g_dp_smp[g_dp_smp_cnt][1] = dp[1];
            g_dp_smp[g_dp_smp_cnt][2] = dp[2];
            g_dp_smp_cnt++;
        }
    }
    update_dp_mode();
}

static void fix_cam_from_world(void) {
    if (!g_sh_fix_cam || !g_cam_valid || g_rec_cnt <= 0) return;
    int ulim = (g_rec_cnt < PREV_CAP) ? g_rec_cnt : PREV_CAP;
    for (int k = 0; k < PREV_BK; k++) g_uniq_bk[k] = -1;
    for (int i = 0; i < ulim; i++) {
        const struct DrawRec *r = &g_rec[i];
        if (!r->valid) { g_uniq_next[i] = -1; continue; }
        uint32_t h = prev_hash(r->vbo, r->ebo, r->count, r->first, r->indices, r->pos_ptr, r->role);
        g_uniq_next[i] = g_uniq_bk[h];
        g_uniq_bk[h] = i;
    }

    int nc = 0, seen_wr = 0;
    float max_cdr = 0.0f;
    for (int pass = 0; pass < 3 && nc < WCAM_MAX; pass++) {
        for (int i = 0; i < ulim && nc < WCAM_MAX; i++) {
            const struct DrawRec *r = &g_rec[i];
            if (!r->valid || r->role != ROLE_WORLD || !r->has_mvp) continue;
            if (!is_uniq_fast(i)) continue;
            int wid = find_wref_id(r);
            if (pass == 0 && wid < 0) continue;
            if (pass == 1 && (wid >= 0 || r->count < 90)) continue;
            if (pass == 2 && (wid >= 0 || r->count >= 90)) continue;
            if (!is_persp_mat(r->mvp)) continue;
            struct CamBasis cb;
            if (!extract_cam(r->mvp, &cb)) continue;
            if (gf_abs(cb.r[2]) > 0.03f) continue;
            if (gf_abs(cb.fx - g_cam.fx) > g_cam.fx * 0.02f ||
                gf_abs(cb.fy - g_cam.fy) > g_cam.fy * 0.02f) continue;
            float dr = cam_rot_diff(&cb, &g_cam);
            if (dr > max_cdr) max_cdr = dr;
            if (dr > 0.85f) continue;
            if (wid >= 0) {
                g_wref[wid].last_seen = g_frame_id;
                seen_wr++;
            } else if (dr < 0.0025f && r->count >= 60) {
                add_wref(r);
            }
            g_wcand[nc].cb = cb;
            g_wcand[nc].org[0] = r->camrel_org[0];
            g_wcand[nc].org[1] = r->camrel_org[1];
            g_wcand[nc].org[2] = r->camrel_org[2];
            g_wcand[nc].dr_sky = dr;
            g_wcand[nc].wid = wid;
            nc++;
        }
    }
    if (nc <= 0) {
        if (g_wld_miss_logs < 12 && (g_frame_id % 10u) == 0u) {
            g_wld_miss_logs++;
            char mmsg[180];
            snprintf(mmsg, sizeof(mmsg), "wld-miss f=%u nc=0 rec=%d wref=%d cdr=%.3f",
                     g_frame_id, g_rec_cnt, g_wref_cnt, max_cdr);
            glog(mmsg);
        }
        recompute_dp_vel_clean();
        return;
    }

    int best_i = -1, best_wr = 0, best_tot = 0;
    float best_dr = 9.0f, best_spread = 0.0f;
    int max_wc = 0, max_tc = 0;
    float max_sp = 0.0f;
    for (int i = 0; i < nc; i++) {
        uint64_t wmask0 = 0ULL, wmask1 = 0ULL;
        int tc = 0;
        float minx = g_wcand[i].org[0], maxx = minx;
        float miny = g_wcand[i].org[1], maxy = miny;
        float minz = g_wcand[i].org[2], maxz = minz;
        for (int j = 0; j < nc; j++) {
            if (cam_rot_diff(&g_wcand[i].cb, &g_wcand[j].cb) > 0.0015f) continue;
            tc++;
            if (g_wcand[j].wid >= 0 && g_wcand[j].wid < 64) {
                wmask0 |= (1ULL << g_wcand[j].wid);
            } else if (g_wcand[j].wid >= 64 && g_wcand[j].wid < 128) {
                wmask1 |= (1ULL << (g_wcand[j].wid - 64));
            }
            float ox = g_wcand[j].org[0], oy = g_wcand[j].org[1], oz = g_wcand[j].org[2];
            if (ox < minx) minx = ox; if (ox > maxx) maxx = ox;
            if (oy < miny) miny = oy; if (oy > maxy) maxy = oy;
            if (oz < minz) minz = oz; if (oz > maxz) maxz = oz;
        }
        int wc = popcnt64(wmask0) + popcnt64(wmask1);
        float sp = maxx - minx;
        if (maxy - miny > sp) sp = maxy - miny;
        if (maxz - minz > sp) sp = maxz - minz;
        if (wc > max_wc) max_wc = wc;
        if (tc > max_tc) max_tc = tc;
        if (sp > max_sp) max_sp = sp;
        int ok = (wc >= 2 && sp >= 100.0f) || (tc >= 3 && sp >= 200.0f);
        if (!ok) continue;
        int better = 0;
        if (best_i < 0) better = 1;
        else if (wc != best_wr) better = (wc > best_wr);
        else if (tc != best_tot) better = (tc > best_tot);
        else if (g_wcand[i].dr_sky < best_dr) better = 1;
        if (better) {
            best_i = i; best_wr = wc; best_tot = tc;
            best_dr = g_wcand[i].dr_sky; best_spread = sp;
        }
    }
    if (best_i < 0) {
        if (g_wld_miss_logs < 12 && (g_frame_id % 10u) == 0u) {
            g_wld_miss_logs++;
            char mmsg[200];
            snprintf(mmsg, sizeof(mmsg), "wld-miss f=%u nc=%d seen=%d wref=%d mwc=%d mtc=%d msp=%.1f cdr=%.3f",
                     g_frame_id, nc, seen_wr, g_wref_cnt, max_wc, max_tc, max_sp, max_cdr);
            glog(mmsg);
        }
        recompute_dp_vel_clean();
        return;
    }

    float sr[3] = {0}, su[3] = {0}, sf[3] = {0};
    int ac = 0;
    for (int j = 0; j < nc; j++) {
        if (cam_rot_diff(&g_wcand[best_i].cb, &g_wcand[j].cb) > 0.0015f) continue;
        for (int k = 0; k < 3; k++) {
            sr[k] += g_wcand[j].cb.r[k];
            su[k] += g_wcand[j].cb.u[k];
            sf[k] += g_wcand[j].cb.f[k];
        }
        ac++;
    }
    if (ac <= 0) {
        recompute_dp_vel_clean();
        return;
    }
    {
        float iac = 1.0f / (float)ac;
        for (int k = 0; k < 3; k++) { sr[k] *= iac; su[k] *= iac; sf[k] *= iac; }
    }
    if (gf_norm3(sr) <= 1e-4f) {
        recompute_dp_vel_clean();
        return;
    }
    float d = su[0]*sr[0] + su[1]*sr[1] + su[2]*sr[2];
    su[0] -= sr[0]*d; su[1] -= sr[1]*d; su[2] -= sr[2]*d;
    if (gf_norm3(su) <= 1e-4f) {
        recompute_dp_vel_clean();
        return;
    }
    float d1 = sf[0]*sr[0] + sf[1]*sr[1] + sf[2]*sr[2];
    float d2 = sf[0]*su[0] + sf[1]*su[1] + sf[2]*su[2];
    sf[0] -= sr[0]*d1 + su[0]*d2;
    sf[1] -= sr[1]*d1 + su[1]*d2;
    sf[2] -= sr[2]*d1 + su[2]*d2;
    if (gf_norm3(sf) <= 1e-4f) {
        recompute_dp_vel_clean();
        return;
    }
    struct CamBasis cb_wld = g_cam;
    for (int k = 0; k < 3; k++) {
        cb_wld.r[k] = sr[k];
        cb_wld.u[k] = su[k];
        cb_wld.f[k] = sf[k];
    }
    float dr_fix = cam_rot_diff(&cb_wld, &g_cam);
    if (dr_fix > 0.08f && !(best_wr >= 6 && ac >= 20 && best_spread >= 120.0f) &&
        (best_spread < 500.0f || best_wr < 2)) {
        if (g_wld_cam_logs < 20 && (g_frame_id % 10u) == 0u) {
            g_wld_cam_logs++;
            char wmsg[200];
            snprintf(wmsg, sizeof(wmsg), "wld-skip f=%u so=%d dr=%.4f n=%d wr=%d wref=%d sp=%.1f",
                     g_frame_id, g_sky_ord, dr_fix, ac, best_wr, g_wref_cnt, best_spread);
            glog(wmsg);
        }
        recompute_dp_vel_clean();
        return;
    }
    if (dr_fix > 0.0005f) {
        g_cam = cb_wld;
        g_wld_cam = cb_wld;
        g_wld_cam_ok = 1;
        g_wld_cam_f = g_frame_id;
        if (g_sky_last_ok) {
            g_sky_wld_dr = cam_rot_diff(&g_sky_last_cb, &cb_wld);
            if (g_sky_wld_dr > 0.01f && g_sky_vec_logs < 6) {
                g_sky_vec_logs++;
                char sv[240];
                snprintf(sv, sizeof(sv),
                         "sky-wld-vec f=%u dr=%.4f sky_f=(%.2f,%.2f,%.2f) wld_f=(%.2f,%.2f,%.2f) sky_r=(%.2f,%.2f,%.2f) wld_r=(%.2f,%.2f,%.2f)",
                         g_frame_id, g_sky_wld_dr,
                         g_sky_last_cb.f[0], g_sky_last_cb.f[1], g_sky_last_cb.f[2],
                         cb_wld.f[0], cb_wld.f[1], cb_wld.f[2],
                         g_sky_last_cb.r[0], g_sky_last_cb.r[1], g_sky_last_cb.r[2],
                         cb_wld.r[0], cb_wld.r[1], cb_wld.r[2]);
                glog(sv);
            }
        }
        for (int i = 0; i < g_rec_cnt; i++) {
            struct DrawRec *r = &g_rec[i];
            if (!r->valid || !r->has_mvp || !is_persp_mat(r->mvp)) continue;
            build_camrel_ex(&cb_wld, r->mvp, r->camrel);
            r->camrel_org[0] = r->camrel[12];
            r->camrel_org[1] = r->camrel[13];
            r->camrel_org[2] = r->camrel[14];
        }
    }
    {
        static int s_wnorm_logged = 0;
        if (!s_wnorm_logged && ac >= 100) {
            s_wnorm_logged = 1;
            char wn[180];
            snprintf(wn, sizeof(wn),
                     "wld-norm f=%u ac=%d dr=%.4f |f|=%.3f |r|=%.3f",
                     g_frame_id, ac, dr_fix,
                     gf_sqrt(gf_dot3(cb_wld.f, cb_wld.f)),
                     gf_sqrt(gf_dot3(cb_wld.r, cb_wld.r)));
            glog(wn);
        }
    }
    recompute_dp_vel_clean();
    if ((g_frame_id == 10u || g_frame_id == 60u || g_frame_id == 180u || g_frame_id == 300u) ||
        (g_wld_cam_logs < 20 && dr_fix > 0.005f && (g_frame_id % 10u) == 0u)) {
        const char *tag = (dr_fix > 0.005f && (g_frame_id % 10u) == 0u) ? "sky-vs-wld" : "wld-cam";
        if (dr_fix > 0.005f && (g_frame_id % 10u) == 0u) g_wld_cam_logs++;
        char wmsg[200];
        snprintf(wmsg, sizeof(wmsg), "%s f=%u so=%d dr=%.4f n=%d wr=%d wref=%d sp=%.1f",
                 tag, g_frame_id, g_sky_ord, dr_fix, ac, best_wr, g_wref_cnt, best_spread);
        glog(wmsg);
    }
}

struct LiveCamCand {
    struct CamBasis cb;
    float org[3];
};
static struct LiveCamCand g_lcand[16];
static int g_lcand_cnt = 0;
static int g_lcam_ok = 0;
static int g_live_cam_logs = 0;
static int g_3d_world_draws = 0;
static uint32_t g_last_3d_f = 0;
static GLint g_last_3d_fbo = 0;
static GLint g_last_3d_vp[4] = {0, 0, 0, 0};
static int g_mb_seen_logged = 0;
static int g_mb_trig_logs = 0;
static int g_mb_miss_logs = 0;
static int g_mb_trig_why = 0;
static int g_mb_trig_r = 0;
static int g_mb_trig_cnt = 0;
static int g_mb_dbg_r = -1, g_mb_dbg_p = -1, g_mb_dbg_h = -1, g_mb_dbg_m = -1;

static void run_shadow_pass(void) {
    if (!init_shadow_gl()) return;
    g_in_sh_pass = 1;
    apply_live_sun();
    fix_cam_from_world();
    update_box_center();

    GLint sv_fbo = 0, sv_prog = 0, sv_vbo = 0, sv_ebo = 0, sv_at = GL_TEXTURE0, sv_t0 = 0;
    GLint sv_vp[4] = {0, 0, 0, 0};
    GLfloat sv_cc[4] = {0, 0, 0, 0};
    GLboolean sv_cm[4] = {1, 1, 1, 1}, sv_dm = 1;
    GLint sv_df = GL_LESS, sv_cmode = GL_BACK;
    glGetIntegerv(GL_CULL_FACE_MODE, &sv_cmode);
    GLfloat sv_pof = 0.0f, sv_pou = 0.0f;
    GLint sv_a0_en = 0, sv_a0_vbo = 0, sv_a0_sz = 0, sv_a0_ty = 0, sv_a0_nm = 0, sv_a0_st = 0;
    void *sv_a0_ptr = NULL;
    GLint sv_a1_en = 0, sv_a1_vbo = 0, sv_a1_sz = 0, sv_a1_ty = 0, sv_a1_nm = 0, sv_a1_st = 0;
    void *sv_a1_ptr = NULL;

    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &sv_fbo);
    glGetIntegerv(GL_VIEWPORT, sv_vp);
    glGetIntegerv(GL_CURRENT_PROGRAM, &sv_prog);
    glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &sv_vbo);
    glGetIntegerv(GL_ELEMENT_ARRAY_BUFFER_BINDING, &sv_ebo);
    glGetIntegerv(GL_ACTIVE_TEXTURE, &sv_at);
    C_ORIG(ActiveTexture, GL_TEXTURE0);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &sv_t0);
    C_ORIG(ActiveTexture, (GLenum)sv_at);
    glGetFloatv(GL_COLOR_CLEAR_VALUE, sv_cc);
    glGetBooleanv(GL_COLOR_WRITEMASK, sv_cm);
    glGetBooleanv(GL_DEPTH_WRITEMASK, &sv_dm);
    glGetIntegerv(GL_DEPTH_FUNC, &sv_df);
    glGetFloatv(GL_POLYGON_OFFSET_FACTOR, &sv_pof);
    glGetFloatv(GL_POLYGON_OFFSET_UNITS, &sv_pou);
    GLboolean e_dt = glIsEnabled(GL_DEPTH_TEST);
    GLboolean e_cf = glIsEnabled(GL_CULL_FACE);
    GLboolean e_bl = glIsEnabled(GL_BLEND);
    GLboolean e_sc = glIsEnabled(GL_SCISSOR_TEST);
    GLboolean e_st = glIsEnabled(GL_STENCIL_TEST);
    GLboolean e_po = glIsEnabled(GL_POLYGON_OFFSET_FILL);
    GLboolean e_di = glIsEnabled(GL_DITHER);
    glGetVertexAttribiv(0, GL_VERTEX_ATTRIB_ARRAY_ENABLED, &sv_a0_en);
    glGetVertexAttribiv(0, GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING, &sv_a0_vbo);
    glGetVertexAttribiv(0, GL_VERTEX_ATTRIB_ARRAY_SIZE, &sv_a0_sz);
    glGetVertexAttribiv(0, GL_VERTEX_ATTRIB_ARRAY_TYPE, &sv_a0_ty);
    glGetVertexAttribiv(0, GL_VERTEX_ATTRIB_ARRAY_NORMALIZED, &sv_a0_nm);
    glGetVertexAttribiv(0, GL_VERTEX_ATTRIB_ARRAY_STRIDE, &sv_a0_st);
    glGetVertexAttribPointerv(0, GL_VERTEX_ATTRIB_ARRAY_POINTER, &sv_a0_ptr);
    glGetVertexAttribiv(1, GL_VERTEX_ATTRIB_ARRAY_ENABLED, &sv_a1_en);
    glGetVertexAttribiv(1, GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING, &sv_a1_vbo);
    glGetVertexAttribiv(1, GL_VERTEX_ATTRIB_ARRAY_SIZE, &sv_a1_sz);
    glGetVertexAttribiv(1, GL_VERTEX_ATTRIB_ARRAY_TYPE, &sv_a1_ty);
    glGetVertexAttribiv(1, GL_VERTEX_ATTRIB_ARRAY_NORMALIZED, &sv_a1_nm);
    glGetVertexAttribiv(1, GL_VERTEX_ATTRIB_ARRAY_STRIDE, &sv_a1_st);
    glGetVertexAttribPointerv(1, GL_VERTEX_ATTRIB_ARRAY_POINTER, &sv_a1_ptr);

    glBindFramebuffer(GL_FRAMEBUFFER, g_sh_fbo);
    init_sys_gl();
    SYS_C(Viewport, 0, 0, g_sh_size, g_sh_size);
    glGetIntegerv(GL_VIEWPORT, g_vp_chk);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    C_ORIG(DepthMask, GL_TRUE);
    C_ORIG(Enable, GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    if (g_sh_cull) { C_ORIG(Enable, GL_CULL_FACE); glCullFace(GL_BACK); }
    else { C_ORIG(Disable, GL_CULL_FACE); }
    C_ORIG(Disable, GL_BLEND);
    C_ORIG(Disable, GL_SCISSOR_TEST);
    C_ORIG(Disable, GL_STENCIL_TEST);
    C_ORIG(Disable, GL_DITHER);
    C_ORIG(Enable, GL_POLYGON_OFFSET_FILL);
    glPolygonOffset(g_sh_poly_f, g_sh_poly_u);
    glClearColor(1.0f, 1.0f, 0.0f, 1.0f);
    C_ORIG(Clear, GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    C_ORIG(UseProgram, g_dp_prog);
    C_ORIG(EnableVertexAttribArray, 0);
    C_ORIG(DisableVertexAttribArray, 1);

    if (g_sh_far_on && g_sh_far_fbo) {
        float shf_dx = g_sh_center_far[0] - g_sh_far_ren_center[0];
        float shf_dy = g_sh_center_far[1] - g_sh_far_ren_center[1];
        float shf_dz = g_sh_center_far[2] - g_sh_far_ren_center[2];
        int do_far = (!g_sh_far_ready || g_sh_far_dirty ||
                      (shf_dx * shf_dx + shf_dy * shf_dy + shf_dz * shf_dz) > 0.25f ||
                      (g_frame_id - g_sh_far_last_f) >= 2);
        if (do_far) {
            glBindFramebuffer(GL_FRAMEBUFFER, g_sh_far_fbo);
            C_ORIG(Viewport, 0, 0, g_sh_far_size, g_sh_far_size);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            if (draw_shadow_records(g_sh_center_far, g_light_mat_far, NULL, NULL, NULL) > 0) {
                memcpy(g_sh_far_ren_center, g_sh_center_far, sizeof(g_sh_far_ren_center));
                memcpy(g_sh_far_ren_lmat, g_light_mat_far, sizeof(g_sh_far_ren_lmat));
                build_prev_table(g_prev_far, g_prev_far_bk, &g_prev_far_cnt, &g_prev_far_ready);
                g_sh_far_ready = 1;
                g_sh_far_dirty = 0;
                g_sh_far_last_f = g_frame_id;
            }
            glBindFramebuffer(GL_FRAMEBUFFER, g_sh_fbo);
            C_ORIG(Viewport, 0, 0, g_sh_size, g_sh_size);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        }
    }
    uint32_t al_play = 0, al_cut = 0, al_nocut = 0;
    uint32_t played = draw_shadow_records(g_sh_center, g_light_mat, &al_play, &al_cut, &al_nocut);
    g_st_played += played;
    if (g_frame_id == 60 || g_frame_id == 180) {
        char acmsg[128];
        snprintf(acmsg, sizeof(acmsg), "alpha-cut f=%u cut=%u nocut=%u aprog=%u cutval=%.2f",
                 g_frame_id, al_cut, al_nocut, g_dp_aprog, g_sh_alpha_cut);
        glog(acmsg);
    }
    if (played > 0) {
        memcpy(g_sh_ren_center, g_sh_center, sizeof(g_sh_ren_center));
        memcpy(g_sh_ren_lmat, g_light_mat, sizeof(g_sh_ren_lmat));
        g_sh_ren_valid = 1;
        g_sh_ready = 1;
    }
    if (g_frame_id == 10 || g_frame_id == 60 || g_frame_id == 180 || g_frame_id == 300) {
        unsigned char cpx[4] = {0}, bl[4] = {0}, br[4] = {0}, tl[4] = {0}, tr[4] = {0};
        GLint maxu = 0;
        int e4 = g_sh_size - 4;
        glGetIntegerv(GL_MAX_TEXTURE_IMAGE_UNITS, &maxu);
        glReadPixels(g_sh_size / 2, g_sh_size / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, cpx);
        glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, bl);
        glReadPixels(e4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, br);
        glReadPixels(4, e4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, tl);
        glReadPixels(e4, e4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, tr);
        GLenum gerr = glGetError();
        char pmsg[280];
        float v_bl = (float)bl[0] / 255.0f + (float)bl[1] / 65025.0f;
        float v_tl = (float)tl[0] / 255.0f + (float)tl[1] / 65025.0f;
        snprintf(pmsg, sizeof(pmsg),
                 "fbo-px f=%u ctr=(%u,%u) bl=(%u,%u) tl=(%u,%u) dz=%.4f vp=(%d,%d,%d,%d) mod(%d%d%d) sys(%d%d%d) err=0x%x",
                 g_frame_id, cpx[0], cpx[1], bl[0], bl[1], tl[0], tl[1], v_tl - v_bl,
                 g_vp_chk[0], g_vp_chk[1], g_vp_chk[2], g_vp_chk[3],
                 g_mod_vp, g_mod_sh, g_mod_m4,
                 g_sys_Viewport != NULL, g_sys_ShaderSource != NULL, g_sys_UniformMatrix4fv != NULL,
                 (unsigned)gerr);
        glog(pmsg);
        if ((g_frame_id == 60 || g_frame_id == 180) && g_rec_cnt > 0) {
            int top[4] = {-1, -1, -1, -1};
            for (int i = 0; i < g_rec_cnt; i++) {
                if (!g_rec[i].valid) continue;
                for (int k = 0; k < 4; k++) {
                    if (top[k] < 0 || g_rec[i].count > g_rec[top[k]].count) {
                        for (int m = 3; m > k; m--) top[m] = top[m - 1];
                        top[k] = i;
                        break;
                    }
                }
            }
            for (int k = 0; k < 4 && top[k] >= 0; k++) {
                const struct DrawRec *d = &g_rec[top[k]];
                char dmsg[240];
                snprintf(dmsg, sizeof(dmsg),
                         "rec#%d f=%u r=%d md=0x%x cnt=%d ix=%d v=%u ps=%d pt=0x%x st=%d nm=%d org=(%.1f,%.1f,%.1f) lt=(%.2f,%.2f,%.2f)",
                         k, g_frame_id, d->role, (unsigned)d->mode, (int)d->count, d->indexed,
                         d->vbo, d->pos_size, (unsigned)d->pos_type, d->pos_stride, (int)d->pos_norm,
                         d->camrel_org[0], d->camrel_org[1], d->camrel_org[2],
                         d->light_mvp[12], d->light_mvp[13], d->light_mvp[14]);
                glog(dmsg);
            }
        }
        if (g_frame_id == 60 && g_rec_cnt > 0) {
            const struct DrawRec *r0 = &g_rec[0];
            char mmsg[240];
            snprintf(mmsg, sizeof(mmsg),
                     "sh-mat cam f=(%.2f,%.2f,%.2f) r0_org=(%.1f,%.1f,%.1f) lmvp_t=(%.2f,%.2f,%.2f)",
                     g_cam.f[0], g_cam.f[1], g_cam.f[2],
                     r0->camrel_org[0], r0->camrel_org[1], r0->camrel_org[2],
                     r0->light_mvp[12], r0->light_mvp[13], r0->light_mvp[14]);
            glog(mmsg);
        }
    }

    C_ORIG(BindBuffer, GL_ARRAY_BUFFER, (GLuint)sv_a0_vbo);
    if (sv_a0_sz >= 1 && sv_a0_sz <= 4 && sv_a0_ty != 0 && (sv_a0_vbo != 0 || sv_a0_ptr != NULL)) {
        C_ORIG(VertexAttribPointer, 0, sv_a0_sz, (GLenum)sv_a0_ty, (GLboolean)sv_a0_nm, sv_a0_st, sv_a0_ptr);
    }
    if (sv_a0_en) C_ORIG(EnableVertexAttribArray, 0);
    else C_ORIG(DisableVertexAttribArray, 0);

    C_ORIG(BindBuffer, GL_ARRAY_BUFFER, (GLuint)sv_vbo);
    C_ORIG(BindBuffer, GL_ELEMENT_ARRAY_BUFFER, (GLuint)sv_ebo);
    C_ORIG(UseProgram, (GLuint)sv_prog);
    glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)sv_fbo);
    SYS_C(Viewport, sv_vp[0], sv_vp[1], sv_vp[2], sv_vp[3]);
    glClearColor(sv_cc[0], sv_cc[1], sv_cc[2], sv_cc[3]);
    glColorMask(sv_cm[0], sv_cm[1], sv_cm[2], sv_cm[3]);
    C_ORIG(DepthMask, sv_dm);
    glDepthFunc((GLenum)sv_df);
    glPolygonOffset(sv_pof, sv_pou);
    if (e_dt) C_ORIG(Enable, GL_DEPTH_TEST); else C_ORIG(Disable, GL_DEPTH_TEST);
    if (g_sh_cull) glCullFace((GLenum)sv_cmode);
    if (e_cf) C_ORIG(Enable, GL_CULL_FACE); else C_ORIG(Disable, GL_CULL_FACE);
    if (e_bl) C_ORIG(Enable, GL_BLEND); else C_ORIG(Disable, GL_BLEND);
    if (e_sc) C_ORIG(Enable, GL_SCISSOR_TEST); else C_ORIG(Disable, GL_SCISSOR_TEST);
    if (e_st) C_ORIG(Enable, GL_STENCIL_TEST); else C_ORIG(Disable, GL_STENCIL_TEST);
    if (e_po) C_ORIG(Enable, GL_POLYGON_OFFSET_FILL); else C_ORIG(Disable, GL_POLYGON_OFFSET_FILL);
    if (e_di) C_ORIG(Enable, GL_DITHER); else C_ORIG(Disable, GL_DITHER);

    C_ORIG(ActiveTexture, GL_TEXTURE0);
    C_ORIG(BindTexture, GL_TEXTURE_2D, (GLuint)sv_t0);
    if (sv_a1_vbo != 0 || sv_a1_ptr != NULL) {
        C_ORIG(BindBuffer, GL_ARRAY_BUFFER, (GLuint)sv_a1_vbo);
        C_ORIG(VertexAttribPointer, 1, sv_a1_sz > 0 ? sv_a1_sz : 4,
               sv_a1_ty ? (GLenum)sv_a1_ty : GL_FLOAT, (GLboolean)sv_a1_nm, sv_a1_st, sv_a1_ptr);
    }
    if (sv_a1_en) C_ORIG(EnableVertexAttribArray, 1); else C_ORIG(DisableVertexAttribArray, 1);
    C_ORIG(BindBuffer, GL_ARRAY_BUFFER, (GLuint)sv_vbo);
    if (g_sh_far_ready && g_sh_far_tex) {
        C_ORIG(ActiveTexture, GL_TEXTURE6);
        C_ORIG(BindTexture, GL_TEXTURE_2D, g_sh_far_tex);
    }
    C_ORIG(ActiveTexture, GL_TEXTURE7);
    C_ORIG(BindTexture, GL_TEXTURE_2D, g_sh_tex);
    C_ORIG(ActiveTexture, (GLenum)sv_at);
    g_tex7_dirty = 0;

    g_in_sh_pass = 0;
    int prev_cands = g_dp_cand_cnt, prev_anc = g_anc_cnt, prev_so = g_sky_ord;
    float prev_dp[3] = { g_sh_dp[0], g_sh_dp[1], g_sh_dp[2] };
    uint32_t sv_odp_hit = g_st_odp_hit, sv_odp_miss = g_st_odp_miss;
    uint32_t sv_odp_fhit = g_st_odp_fhit, sv_odp_fmiss = g_st_odp_fmiss;
    float sv_odp_maxd = g_st_odp_maxd, sv_odp_maxdr = g_st_odp_maxdr;
    if (g_sh_obj_dp) {
        int dp_ok = update_dp_mode();
        if (!dp_ok && g_dp_locked &&
            gf_abs(g_sh_dp[0]) < 16.0f && gf_abs(g_sh_dp[1]) < 16.0f && gf_abs(g_sh_dp[2]) < 16.0f) {
            g_dp_vel[0] = g_sh_dp[0]; g_dp_vel[1] = g_sh_dp[1]; g_dp_vel[2] = g_sh_dp[2];
        }
    } else if (g_dp_cand_cnt > 0 && gf_abs(g_sh_dp[0]) < 4.0f &&
               gf_abs(g_sh_dp[1]) < 4.0f && gf_abs(g_sh_dp[2]) < 4.0f) {
        g_dp_vel[0] = g_sh_dp[0]; g_dp_vel[1] = g_sh_dp[1]; g_dp_vel[2] = g_sh_dp[2];
    } else {
        g_dp_vel[0] = g_dp_vel[1] = g_dp_vel[2] = 0.0f;
    }
    g_dp_smp_cnt = 0;
    g_st_odp_hit = g_st_odp_miss = 0;
    g_st_odp_fhit = g_st_odp_fmiss = 0;
    g_st_odp_maxd = g_st_odp_maxdr = 0.0f;
    build_anchors();
    g_sh_dp[0] = g_dp_vel[0]; g_sh_dp[1] = g_dp_vel[1]; g_sh_dp[2] = g_dp_vel[2];
    g_dp_cand_cnt = 0;
    g_dp_locked = 0;
    if (g_3d_world_draws >= 12 && g_mb_last_f != g_frame_id && (g_mb_str > 0.005f || g_mb_speed > 0.005f) &&
        g_mb_miss_logs < 3 && (g_frame_id % 60u) == 0u) {
        g_mb_miss_logs++;
        char mm[180];
        snprintf(mm, sizeof(mm), "mb-miss f=%u 3dw=%d last_r=%d last_p=%d last_h=%d last_m=%d vp=%dx%d",
                 g_frame_id, g_3d_world_draws, g_mb_dbg_r, g_mb_dbg_p, g_mb_dbg_h, g_mb_dbg_m, g_vp_w, g_vp_h);
        glog(mm);
    }
    g_lcam_ok = 0;
    g_lcam_cand_ok = 0;
    g_lcam_cand_wid = -1;
    g_lcam_cand_wid2 = -1;
    g_lcam_cand_cnt = 0;
    if (g_wld_cam_ok && g_frame_id > g_wld_cam_f + 3u) g_wld_cam_ok = 0;
    g_lcand_cnt = 0;
    g_3d_world_draws = 0;
    g_world_seen = 0;
    g_sky_ord = 0;
    if (g_frame_id == 1 || g_frame_id == 10 || g_frame_id == 60 || g_frame_id == 180 || g_frame_id == 300) {
        char msg[384];
        snprintf(msg, sizeof(msg),
                 "f=%u sky=%u so=%d rec=%d drp=%u play=%u al=%u bp=%u dp=(%.2f,%.2f,%.2f) anc=%d/%d rl(al=%u sn=%u ig=%u un=%u) inv(bd=%u dl=%u) vp=%dx%d rdy=%d frdy=%d",
                 g_frame_id, g_st_sky, prev_so, g_rec_cnt, g_st_rec_drop, played, al_play, g_st_bl_pass,
                 prev_dp[0], prev_dp[1], prev_dp[2], prev_cands, prev_anc,
                 g_st_rl_al, g_st_rl_sn, g_st_rl_ig, g_st_rl_un,
                 g_st_inv_bd, g_st_inv_del, sv_vp[2], sv_vp[3], g_sh_ready, g_sh_far_ready);
        glog(msg);
        if (g_sh_obj_dp) {
            char omsg[220];
            snprintf(omsg, sizeof(omsg), "obj-dp f=%u hit=%u miss=%u fhit=%u fmiss=%u maxd=%.2f maxdr=%.4f so=%d med=(%.2f,%.2f,%.2f) prev=%d fprev=%d",
                     g_frame_id, sv_odp_hit, sv_odp_miss, sv_odp_fhit, sv_odp_fmiss,
                     sv_odp_maxd, sv_odp_maxdr, prev_so,
                     g_dp_vel[0], g_dp_vel[1], g_dp_vel[2], g_prev_cnt, g_prev_far_cnt);
            glog(omsg);
        }
    }
    if (g_sh_obj_dp && g_cam_lag_logs < 12 && sv_odp_maxdr > 0.004f && (g_frame_id % 10u) == 0u) {
        g_cam_lag_logs++;
        char lmsg[220];
        snprintf(lmsg, sizeof(lmsg), "cam-lag f=%u so=%d maxdr=%.4f maxd=%.2f hit=%u miss=%u fhit=%u fmiss=%u med=(%.2f,%.2f,%.2f)",
                 g_frame_id, prev_so, sv_odp_maxdr, sv_odp_maxd,
                 sv_odp_hit, sv_odp_miss, sv_odp_fhit, sv_odp_fmiss,
                 g_dp_vel[0], g_dp_vel[1], g_dp_vel[2]);
        glog(lmsg);
    }
    if (g_frame_id > 0 && (g_frame_id % 60u) == 0u) {
        struct stat st_cfg;
        if (stat(CFG_PATH, &st_cfg) == 0 && st_cfg.st_mtime != g_cfg_mtime) {
            g_cfg_mtime = st_cfg.st_mtime;
            load_cfg();
            build_light_mat();
        }
    }
    g_rec_cnt = 0;
    g_frame_id++;
}

static void hook_ShaderSource(GLuint shader, GLsizei count,
                              const GLchar *const *string, const GLint *length) {
    if (!g_cfg_enabled || count <= 0 || !string) {
        C_ORIG(ShaderSource, shader, count, string, length); return;
    }
    size_t total = 0;
    for (GLsizei i = 0; i < count; i++) {
        if (!string[i]) continue;
        total += (length && length[i] >= 0) ? (size_t)length[i] : strlen(string[i]);
    }
    if (total == 0 || total > MAX_SH_BYTES) {
        C_ORIG(ShaderSource, shader, count, string, length); return;
    }
    char *src = (char *)malloc(total + 1);
    if (!src) { C_ORIG(ShaderSource, shader, count, string, length); return; }
    size_t off = 0;
    for (GLsizei i = 0; i < count; i++) {
        if (!string[i]) continue;
        size_t n = (length && length[i] >= 0) ? (size_t)length[i] : strlen(string[i]);
        memcpy(src + off, string[i], n); off += n;
    }
    src[off] = '\0';

    char name[64];
    pick_name(src, off, name, sizeof(name));
    if (is_ui_shader(name, src)) {
        free(src); C_ORIG(ShaderSource, shader, count, string, length); return;
    }
    dump_shader(name, src, off);
    int is_alpha = (strcmp(name, "alphatest.fsh") == 0) ||
                   (strstr(name, "BumpMain") != NULL && strstr(src, "#define CFG_ALPHA_MASK") != NULL);
    int is_skinned = (strcmp(name, "vs3DCoreGLSLMaterial.vsh") == 0 && strstr(src, "#define NUM_ANIM_WEIGHT") != NULL);

    char *patched = NULL;
    const char *tag = NULL;
    char ov_path[256];
    snprintf(ov_path, sizeof(ov_path), SH_DIR "/%s", name);
    size_t ov_len = 0;
    char *ov = read_text_file(ov_path, &ov_len);
    if (ov) {
        patched = merge_defines(src, ov, ov_len);
        free(ov);
        tag = "override";
    } else if (g_shadow_mode > 0) {
        if (is_world_vs(name)) {
            patched = inject_vs_shadow(name, src, off);
            tag = "sh-vs";
        } else if (is_world_fs(name)) {
            patched = inject_fs_shadow(src, off);
            tag = "sh-fs";
        }
    }

    pthread_mutex_lock(&g_mu);
    struct ShRec *r = sh_slot(shader);
    if (r->orig_src) { free(r->orig_src); r->orig_src = NULL; }
    r->id = shader;
    r->is_alpha = is_alpha;
    if (strcmp(name, "vs3DCoreGLSLMaterial.vsh") == 0) r->is_skinned = is_skinned;
    snprintf(r->name, sizeof(r->name), "%s", name);
    if (patched) { r->overridden = 1; r->orig_src = src; }
    else { r->overridden = 0; }
    pthread_mutex_unlock(&g_mu);

    if (patched) {
        char msg[128];
        snprintf(msg, sizeof(msg), "%s %s (shader=%u)", tag, name, shader);
        glog(msg);
        const GLchar *arr[1] = { patched };
        C_ORIG(ShaderSource, shader, 1, arr, NULL);
        free(patched);
    } else {
        free(src);
        C_ORIG(ShaderSource, shader, count, string, length);
    }
}

static void hook_CompileShader(GLuint shader) {
    C_ORIG(CompileShader, shader);
    char *fallback = NULL;
    char name[64] = {0};
    int overridden = 0;
    pthread_mutex_lock(&g_mu);
    struct ShRec *r = sh_slot(shader);
    if (r->id == shader && r->overridden) {
        overridden = 1;
        snprintf(name, sizeof(name), "%s", r->name);
        fallback = r->orig_src;
        r->orig_src = NULL;
        r->overridden = 0;
    }
    pthread_mutex_unlock(&g_mu);
    if (!overridden) return;
    GLint ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (ok) {
        g_prog_ver++;
    } else {
        char logbuf[480]; logbuf[0] = '\0';
        glGetShaderInfoLog(shader, (GLsizei)sizeof(logbuf), NULL, logbuf);
        char msg[600];
        snprintf(msg, sizeof(msg), "compile FAIL %s -> fallback: %s", name, logbuf);
        glog(msg);
        if (fallback) {
            const GLchar *arr[1] = { fallback };
            C_ORIG(ShaderSource, shader, 1, arr, NULL);
            C_ORIG(CompileShader, shader);
        }
    }
    if (fallback) free(fallback);
}

static void hook_AttachShader(GLuint program, GLuint shader) {
    C_ORIG(AttachShader, program, shader);
    char ign_name[64];
    ign_name[0] = '\0';
    pthread_mutex_lock(&g_mu);
    struct ShRec *s = sh_slot(shader);
    if (s->id == shader && s->name[0]) {
        struct ProgRec *p = prog_slot(program);
        p->ver = 0;
        const char *n = s->name;
        if (strcmp(n, "vsSkyBox.vsh") == 0 || strcmp(n, "fsSkyBox.fsh") == 0) p->role = ROLE_SKY;
        else if (strstr(n, "Water") || strcmp(n, "vsPassThrough.vsh") == 0 ||
                 strcmp(n, "vsDiUI.vsh") == 0 || strcmp(n, "fsDiUI.fsh") == 0) {
            p->role = ROLE_IGNORE;
            snprintf(ign_name, sizeof(ign_name), "%s", n);
        }
        else if (p->role != ROLE_IGNORE && p->role != ROLE_SKY) {
            if (strcmp(n, "vs3DCoreGLSLMaterial.vsh") == 0) { p->role = ROLE_WORLD_SKIN; p->is_skinned = s->is_skinned; }
            else if (s->is_alpha) p->role = ROLE_ALPHA;
            else if (p->role == ROLE_UNKNOWN && (is_world_vs(n) || is_world_fs(n))) p->role = ROLE_WORLD;
        }
    }
    pthread_mutex_unlock(&g_mu);
    static int s_ign_logs = 0;
    if (ign_name[0] && s_ign_logs < 16) {
        s_ign_logs++;
        char imsg[140];
        snprintf(imsg, sizeof(imsg), "ign-prog p=%u sh=%s", program, ign_name);
        glog(imsg);
    }
}

static void hook_LinkProgram(GLuint program) {
    C_ORIG(LinkProgram, program);
    struct ProgRec *p = prog_slot(program);
    p->ver = 0;
    p->uv_queried = 0;
    p->loc_uv = -1;
    p->loc_diff = -1;
    p->diff_unit = 0;
    p->sun_ver = 0;
}

static int is_recv_role(int r) {
    return r == ROLE_WORLD || r == ROLE_ALPHA || r == ROLE_WORLD_SKIN;
}

static GLuint g_sh_prog_seen[12];
static int g_sh_prog_cnt = 0;
static float gf_sin(float x) {
    const float PI = 3.14159265f;
    const float TWO_PI = 6.28318530f;
    const float HALF_PI = 1.57079632f;
    float q = (float)((int)(x * 0.15915494f));
    x -= q * TWO_PI;
    while (x > PI) x -= TWO_PI;
    while (x < -PI) x += TWO_PI;
    if (x > HALF_PI) x = PI - x;
    else if (x < -HALF_PI) x = -PI - x;
    float x2 = x * x;
    return x * (1.0f - x2 * (1.0f / 6.0f - x2 * (1.0f / 120.0f - x2 * (1.0f / 5040.0f))));
}

static float gf_cos(float x) {
    return gf_sin(x + 1.57079632f);
}

static void compute_fog_color(float out[3]) {
    if (!g_fog_color_auto) {
        out[0] = g_fog_r;
        out[1] = g_fog_g;
        out[2] = g_fog_b;
        return;
    }
    float elev = gf_clamp(g_sun_dir[2], 0.0f, 1.0f);
    float t = gf_clamp((elev - 0.06f) / 0.36f, 0.0f, 1.0f);
    t = t * t * (3.0f - 2.0f * t);
    out[0] = 0.76f + (0.66f - 0.76f) * t;
    out[1] = 0.62f + (0.79f - 0.62f) * t;
    out[2] = 0.50f + (0.93f - 0.50f) * t;
}

static void update_sway_mat(void) {
    if (!g_sway_on || !g_cam_valid || g_sway_amp <= 0.001f) {
        g_sway_mat_ok = 0;
        return;
    }
    if (g_sway_frame == g_frame_id && g_sway_mat_ok) return;
    float afx = gf_abs(g_cam.fx), afy = gf_abs(g_cam.fy);
    if (afx < 1e-4f || afy < 1e-4f) {
        g_sway_mat_ok = 0;
        return;
    }
    g_sway_frame = g_frame_id;
    float t = get_time_sec() * g_sway_speed;
    float amp = gf_clamp(g_sway_amp, 0.0f, 2.0f);
    float roll = (0.0075f * gf_sin(t * 1.12f) + 0.0038f * gf_sin(t * 2.31f + 1.1f)) * amp;
    float tx   = (0.0018f * gf_sin(t * 0.88f + 2.0f) + 0.0009f * gf_sin(t * 1.79f)) * amp;
    float ty   = (0.0034f * gf_sin(t * 2.85f) + 0.0018f * gf_sin(t * 6.10f + 0.7f)) * amp;
    float max_roll = 0.0113f * amp;
    float max_ty = 0.0052f * amp;
    float zoom = gf_clamp(1.0f + (afy / afx) * max_roll + max_ty + 0.004f, 1.0f, 1.12f);
    float c = gf_cos(roll) * zoom;
    float sn = gf_sin(roll) * zoom;
    float rx = g_cam.fx / g_cam.fy;
    float ry = g_cam.fy / g_cam.fx;
    memset(g_sway_mat, 0, sizeof(g_sway_mat));
    g_sway_mat[0] = c;
    g_sway_mat[1] = ry * sn;
    g_sway_mat[4] = -rx * sn;
    g_sway_mat[5] = c;
    g_sway_mat[10] = 1.0f;
    g_sway_mat[12] = tx;
    g_sway_mat[13] = ty;
    g_sway_mat[15] = 1.0f;
    g_sway_mat_ok = 1;
}

static void sync_prog_shadow(struct ProgRec *pr) {
    if (g_sh_ready) {
        GLenum cur_at = g_active_tex ? g_active_tex : GL_TEXTURE0;
        C_ORIG(ActiveTexture, GL_TEXTURE7);
        C_ORIG(BindTexture, GL_TEXTURE_2D, g_sh_tex);
        if (g_sh_far_ready && g_sh_far_tex) {
            C_ORIG(ActiveTexture, GL_TEXTURE6);
            C_ORIG(BindTexture, GL_TEXTURE_2D, g_sh_far_tex);
        }
        C_ORIG(ActiveTexture, cur_at);
        g_tex7_dirty = 0;
    }
    if (pr->sync_frame != g_frame_id) {
        pr->sync_frame = g_frame_id;
        if (pr->loc_sh_map >= 0) C_ORIG(Uniform1i, pr->loc_sh_map, 7);
        if (pr->loc_sh_map_far >= 0) C_ORIG(Uniform1i, pr->loc_sh_map_far, 6);
        if (pr->loc_sh_texel >= 0) C_ORIG(Uniform1f, pr->loc_sh_texel, 1.0f / (float)g_sh_size);
        if (pr->loc_sh_texel_far >= 0) C_ORIG(Uniform1f, pr->loc_sh_texel_far, 1.0f / (float)(g_sh_far_size > 0 ? g_sh_far_size : 1024));
        if (pr->sun_ver != g_sun_ver && pr->has_mvp && pr->is_persp && pr->loc_to_sh >= 0 && g_cam_valid) {
            pr->sun_ver = g_sun_ver;
            build_to_shadow(pr->last_mvp, pr->last_to_sh, pr->role == ROLE_WORLD);
            C_ORIG(UniformMatrix4fv, pr->loc_to_sh, 1, GL_FALSE, pr->last_to_sh);
        }
        if (pr->loc_sh_bias >= 0) C_ORIG(Uniform1f, pr->loc_sh_bias, eff_sh_bias());
        if (pr->loc_sh_bias_far >= 0) C_ORIG(Uniform1f, pr->loc_sh_bias_far, eff_sh_bias_far());
        if (pr->loc_sh_str >= 0) C_ORIG(Uniform1f, pr->loc_sh_str, g_eff_sh_str);
        if (pr->loc_sh_dbg >= 0) C_ORIG(Uniform1f, pr->loc_sh_dbg, g_shadow_mode >= 2 ? (float)(g_shadow_mode - 1) : 0.0f);
        if (pr->loc_fog_range >= 0) {
            float span = g_fog_end - g_fog_start;
            if (span < 10.0f) span = 10.0f;
            C_ORIG(Uniform3f, pr->loc_fog_range, g_fog_start, 1.0f / span, gf_clamp(g_fog_density, 0.0f, 1.0f));
        }
        if (pr->loc_fog_col >= 0) {
            float fc[3];
            compute_fog_color(fc);
            C_ORIG(Uniform3f, pr->loc_fog_col, fc[0], fc[1], fc[2]);
        }
        if (pr->loc_fog_curve >= 0) C_ORIG(Uniform1f, pr->loc_fog_curve, g_fog_curve);
    }
    int on = (g_shadow_mode > 0 && g_sh_ready && g_cam_valid && pr->has_mvp && pr->is_persp && g_eff_sh_str > 0.005f);
    int far_on = (on && g_sh_far_on && g_sh_far_ready);
    int fog_on = (g_fog_on && g_cam_valid && pr->has_mvp && pr->is_persp && g_fog_density > 0.005f);
    if (pr->loc_sh_on >= 0) C_ORIG(Uniform1f, pr->loc_sh_on, on ? 1.0f : 0.0f);
    if (pr->loc_sh_far_on >= 0) C_ORIG(Uniform1f, pr->loc_sh_far_on, far_on ? 1.0f : 0.0f);
    if (pr->loc_fog_on >= 0) C_ORIG(Uniform1f, pr->loc_fog_on, fog_on ? 1.0f : 0.0f);
    {
        const float *sv = g_live_sun_valid ? g_live_sun : g_sun_dir;
        float sx = sv[0], sy = sv[1], sz = sv[2];
        if (g_sh_sun_flip) { sx = -sx; sy = -sy; sz = -sz; }
        else if (g_sh_auto_flip_neg && sz < -0.02f) { sx = -sx; sy = -sy; sz = -sz; }
        if (sz > 0.02f && sz < 0.06f) sz = 0.06f;
        float sl = gf_sqrt(sx * sx + sy * sy + sz * sz);
        if (sl > 1e-4f) { sx /= sl; sy /= sl; sz /= sl; }
        else { sx = 0.42f; sy = 0.58f; sz = 0.70f; }
        if (pr->loc_sun_dir >= 0) C_ORIG(Uniform3f, pr->loc_sun_dir, sx, sy, sz);
    }
    if (pr->loc_rt_fx >= 0) glUniform4f(pr->loc_rt_fx, g_gi_str, g_scat_str, g_grade_str, g_sh_lift);
    if (pr->loc_refl_fx >= 0) glUniform4f(pr->loc_refl_fx, g_spec_str, g_spec_gloss, g_fres_str, g_ice_grade);
    if (pr->loc_color_fx >= 0) glUniform4f(pr->loc_color_fx, g_brightness, g_contrast, g_gamma, g_saturation);
    if (pr->loc_cam_f >= 0 || pr->loc_cam_r >= 0 || pr->loc_cam_u >= 0) {
        if (g_cam_valid && gf_abs(g_cam.fx) > 1e-4f && gf_abs(g_cam.fy) > 1e-4f) {
            float inv_fx = 1.0f / g_cam.fx;
            float inv_fy = 1.0f / g_cam.fy;
            if (pr->loc_cam_f >= 0) C_ORIG(Uniform3f, pr->loc_cam_f, g_cam.f[0], g_cam.f[1], g_cam.f[2]);
            if (pr->loc_cam_r >= 0) C_ORIG(Uniform3f, pr->loc_cam_r, g_cam.r[0] * inv_fx, g_cam.r[1] * inv_fx, g_cam.r[2] * inv_fx);
            if (pr->loc_cam_u >= 0) C_ORIG(Uniform3f, pr->loc_cam_u, g_cam.u[0] * inv_fy, g_cam.u[1] * inv_fy, g_cam.u[2] * inv_fy);
        } else {
            if (pr->loc_cam_f >= 0) C_ORIG(Uniform3f, pr->loc_cam_f, 0.0f, 1.0f, 0.0f);
            if (pr->loc_cam_r >= 0) C_ORIG(Uniform3f, pr->loc_cam_r, 0.0f, 0.0f, 0.0f);
            if (pr->loc_cam_u >= 0) C_ORIG(Uniform3f, pr->loc_cam_u, 0.0f, 0.0f, 0.0f);
        }
    }
    if (g_shadow_mode > 0 && g_cam_valid && pr->has_mvp && pr->is_persp && pr->loc_to_sh >= 0) {
        build_to_shadow(pr->last_mvp, pr->last_to_sh, pr->role == ROLE_WORLD);
        C_ORIG(UniformMatrix4fv, pr->loc_to_sh, 1, GL_FALSE, pr->last_to_sh);
    }
    if (g_cam_valid && pr->has_mvp && pr->is_persp && pr->loc_nmat >= 0) {
        float cr_n[16], nmat[9];
        build_camrel(pr->last_mvp, cr_n);
        build_nmat_from_camrel(cr_n, nmat);
        glUniformMatrix3fv(pr->loc_nmat, 1, GL_FALSE, nmat);
    }
    if (g_shadow_mode > 0 && g_cam_valid && pr->has_mvp && pr->is_persp && pr->loc_to_sh_far >= 0 && g_sh_far_on && g_sh_far_ready) {
        float to_sh_far[16];
        build_to_shadow_far(pr->last_mvp, to_sh_far, 1);
        C_ORIG(UniformMatrix4fv, pr->loc_to_sh_far, 1, GL_FALSE, to_sh_far);
    }
    if (g_sh_ready && g_sh_prog_cnt < 12 && pr->loc_sh_map >= 0) {
        int seen = 0;
        for (int i = 0; i < g_sh_prog_cnt; i++) if (g_sh_prog_seen[i] == pr->prog) seen = 1;
        if (!seen) {
            g_sh_prog_seen[g_sh_prog_cnt++] = pr->prog;
            GLint mv = -99, mvF = -99, b6 = -1, b7 = -1, cur_at = GL_TEXTURE0;
            glGetUniformiv(pr->prog, pr->loc_sh_map, &mv);
            if (pr->loc_sh_map_far >= 0) glGetUniformiv(pr->prog, pr->loc_sh_map_far, &mvF);
            glGetIntegerv(GL_ACTIVE_TEXTURE, &cur_at);
            C_ORIG(ActiveTexture, GL_TEXTURE6);
            glGetIntegerv(GL_TEXTURE_BINDING_2D, &b6);
            C_ORIG(ActiveTexture, GL_TEXTURE7);
            glGetIntegerv(GL_TEXTURE_BINDING_2D, &b7);
            C_ORIG(ActiveTexture, (GLenum)cur_at);
            char pmsg[360];
            snprintf(pmsg, sizeof(pmsg),
                     "sh-prog p=%u r=%d sk=%d loc(mvp=%d pos=%d to=%d map=%d on=%d b=%d st=%d db=%d) fl(to=%d mp=%d on=%d tx=%d b=%d) mv=%d mvF=%d b6=%d b7=%d fsh=%u sh=%u err=0x%x",
                     pr->prog, pr->role, pr->is_skinned, pr->loc_mvp, pr->loc_pos,
                     pr->loc_to_sh, pr->loc_sh_map, pr->loc_sh_on,
                     pr->loc_sh_bias, pr->loc_sh_str, pr->loc_sh_dbg,
                     pr->loc_to_sh_far, pr->loc_sh_map_far, pr->loc_sh_far_on,
                     pr->loc_sh_texel_far, pr->loc_sh_bias_far,
                     mv, mvF, b6, b7, g_sh_far_tex, g_sh_tex, (unsigned)glGetError());
            glog(pmsg);
        }
    }
}

static void hook_UseProgram(GLuint program) {
    int ord_r = -1, ord_persp = -1;
    C_ORIG(UseProgram, program);
    g_cur_prog = program;
    if (!g_cfg_enabled || g_in_sh_pass || program == 0) return;
    struct ProgRec *pr = prog_slot(program);
    if (program && pr) { ord_r = pr->role; ord_persp = pr->is_persp; }
    if (pr->ver != g_prog_ver) {
        pr->ver = g_prog_ver;
        pr->loc_time = glGetUniformLocation(program, "uGfxTime");
        pr->loc_mvp = glGetUniformLocation(program, "mvp");
        pr->loc_pos = glGetAttribLocation(program, "position");
        pr->loc_main_light = glGetUniformLocation(program, "mainLightDir");
        pr->loc_to_sh = glGetUniformLocation(program, "uGfxToShadow");
        pr->loc_sh_map = glGetUniformLocation(program, "uGfxShadowMap");
        pr->loc_sh_on = glGetUniformLocation(program, "uGfxShadowOn");
        pr->loc_sh_texel = glGetUniformLocation(program, "uGfxTexel");
        pr->loc_sh_bias = glGetUniformLocation(program, "uGfxBias");
        pr->loc_sh_str = glGetUniformLocation(program, "uGfxShStr");
        pr->loc_sh_dbg = glGetUniformLocation(program, "uGfxShDbg");
        pr->loc_to_sh_far = glGetUniformLocation(program, "uGfxToShadowFar");
        pr->loc_sh_map_far = glGetUniformLocation(program, "uGfxShadowMapFar");
        pr->loc_sh_far_on = glGetUniformLocation(program, "uGfxShadowFarOn");
        pr->loc_sh_texel_far = glGetUniformLocation(program, "uGfxTexelFar");
        pr->loc_sh_bias_far = glGetUniformLocation(program, "uGfxBiasFar");
        pr->loc_fog_on = glGetUniformLocation(program, "uGfxFogOn");
        pr->loc_fog_range = glGetUniformLocation(program, "uGfxFogRange");
        pr->loc_fog_col = glGetUniformLocation(program, "uGfxFogColor");
        pr->loc_fog_curve = glGetUniformLocation(program, "uGfxFogCurve");
        pr->loc_cam_f = glGetUniformLocation(program, "uGfxCamF");
        pr->loc_cam_r = glGetUniformLocation(program, "uGfxCamR");
        pr->loc_cam_u = glGetUniformLocation(program, "uGfxCamU");
        pr->loc_sun_dir = glGetUniformLocation(program, "uGfxSunDir");
        pr->loc_rt_fx = glGetUniformLocation(program, "uGfxRtFx");
        pr->loc_nmat = glGetUniformLocation(program, "uGfxNMat");
        pr->loc_refl_fx = glGetUniformLocation(program, "uGfxReflFx");
        pr->loc_color_fx = glGetUniformLocation(program, "uGfxColor");
        if (pr->loc_sh_map_far >= 0) C_ORIG(Uniform1i, pr->loc_sh_map_far, 6);
        if (pr->loc_sh_map >= 0) C_ORIG(Uniform1i, pr->loc_sh_map, 7);
    }
    if (pr->loc_time >= 0) C_ORIG(Uniform1f, pr->loc_time, get_time_sec());
    if ((g_shadow_mode > 0 || g_fog_on || g_gi_str > 0.005f || g_grade_str > 0.005f || g_sh_lift > 0.005f || g_spec_str > 0.005f || g_fres_str > 0.005f || g_ice_grade > 0.005f || gf_abs(g_brightness - 1.0f) > 0.005f || gf_abs(g_contrast - 1.0f) > 0.005f || gf_abs(g_gamma - 1.0f) > 0.005f || gf_abs(g_saturation - 1.0f) > 0.005f) && is_recv_role(pr->role)) sync_prog_shadow(pr);
    if (ord_r >= 0) {
        static int s_ord_state = 0, s_ord_cnt = 0, s_ord_ui = 0;
        static unsigned s_ord_frame = 0;
        static int s_ord_lr = -99, s_ord_lp = -99, s_ord_lf = -999;
        unsigned ord_gf = (unsigned)g_frame_id;
        if (s_ord_state == 0 && ord_r == ROLE_WORLD && ord_persp && ord_gf >= 30u) {
            s_ord_state = 1;
            s_ord_frame = ord_gf + 1u;
        } else if (s_ord_state == 1 && ord_gf > s_ord_frame) {
            s_ord_state = 2;
        } else if (s_ord_state == 1 && ord_gf == s_ord_frame) {
            GLint ord_fbo = 0;
            glGetIntegerv(GL_FRAMEBUFFER_BINDING, &ord_fbo);
            int chg = (ord_r != s_ord_lr || ord_persp != s_ord_lp || (int)ord_fbo != s_ord_lf);
            int is_ui_or_fbo = (!ord_persp || (int)ord_fbo != 0 || ord_r == ROLE_IGNORE);
            int take_main = (s_ord_cnt < 80);
            int take_bonus = (!take_main && is_ui_or_fbo && s_ord_ui < 24);
            if (chg && (take_main || take_bonus)) {
                s_ord_lr = ord_r;
                s_ord_lp = ord_persp;
                s_ord_lf = (int)ord_fbo;
                if (take_main) s_ord_cnt++;
                else s_ord_ui++;
                GLint ord_vp[4] = {0, 0, 0, 0};
                glGetIntegerv(GL_VIEWPORT, ord_vp);
                char ord_msg[140];
                snprintf(ord_msg, sizeof(ord_msg),
                         "def-ord f=%u #%d p=%u r=%d persp=%d fbo=%d vp=%dx%d",
                         ord_gf, s_ord_cnt + s_ord_ui, (unsigned)program, ord_r, ord_persp,
                         (int)ord_fbo, (int)ord_vp[2], (int)ord_vp[3]);
                glog(ord_msg);
            }
        }
    }
}

static void live_cam_from_mvp(int role, const float val[16]) {
    (void)role; (void)val; return; /* v2.22: disabled rogue 67deg live-cam lock */
    struct CamBasis cb;
    if (!extract_cam(val, &cb)) return;
    if (gf_abs(cb.r[2]) > 0.03f) return;
    if (gf_abs(cb.fx - g_cam.fx) > g_cam.fx * 0.02f ||
        gf_abs(cb.fy - g_cam.fy) > g_cam.fy * 0.02f) return;
    float e0 = val[12] / cb.fx, e1 = val[13] / cb.fy, e2 = val[15];
    float ox = cb.r[0] * e0 + cb.u[0] * e1 + cb.f[0] * e2;
    float oy = cb.r[1] * e0 + cb.u[1] * e1 + cb.f[1] * e2;
    float oz = cb.r[2] * e0 + cb.u[2] * e1 + cb.f[2] * e2;
    for (int i = 0; i < g_lcand_cnt; i++) {
        if (cam_rot_diff(&cb, &g_lcand[i].cb) > 0.0015f) continue;
        float dx = ox - g_lcand[i].org[0];
        float dy = oy - g_lcand[i].org[1];
        float dz = oz - g_lcand[i].org[2];
        if (dx * dx + dy * dy + dz * dz >= 22500.0f) {
            float dr = cam_rot_diff(&cb, &g_cam);
            g_cam = cb;
            g_lcam_ok = 1;
            if (dr > 0.005f && g_live_cam_logs < 16) {
                g_live_cam_logs++;
                char lm[160];
                snprintf(lm, sizeof(lm), "live-cam(pair) f=%u dr=%.4f d=%.1f",
                         g_frame_id, dr, gf_sqrt(dx * dx + dy * dy + dz * dz));
                glog(lm);
            }
            return;
        }
    }
    if (g_lcand_cnt < 16) {
        int dup = 0;
        for (int i = 0; i < g_lcand_cnt; i++) {
            if (cam_rot_diff(&cb, &g_lcand[i].cb) <= 0.0015f) {
                float dx = ox - g_lcand[i].org[0];
                float dy = oy - g_lcand[i].org[1];
                float dz = oz - g_lcand[i].org[2];
                if (dx * dx + dy * dy + dz * dz < 25.0f) { dup = 1; break; }
            }
        }
        if (!dup) {
            g_lcand[g_lcand_cnt].cb = cb;
            g_lcand[g_lcand_cnt].org[0] = ox;
            g_lcand[g_lcand_cnt].org[1] = oy;
            g_lcand[g_lcand_cnt].org[2] = oz;
            g_lcand_cnt++;
        }
    }
}

static void hook_UniformMatrix4fv(GLint loc, GLsizei count, GLboolean trans, const GLfloat *val) {
    C_ORIG(UniformMatrix4fv, loc, count, trans, val);
    if (!g_cfg_enabled || g_in_sh_pass || !g_cur_prog || !val || count != 1 || trans) return;
    struct ProgRec *pr = prog_slot(g_cur_prog);
    if (loc != pr->loc_mvp) return;
    memcpy(pr->last_mvp, val, 16 * sizeof(float));
    pr->has_mvp = 1;
    pr->is_persp = is_persp_mat(val);
    if (pr->role == ROLE_SKY) {
        ensure_vp();
        struct CamBasis tmp;
        if (g_vp_w >= 400 && g_vp_h >= 240 && g_vp_w * 4 >= g_max_vp_w * 3) {
            if (extract_cam(val, &tmp)) {
                g_sky_last_cb = tmp;
                g_sky_last_ok = 1;
                if (g_wld_cam_ok && g_sky_wld_dr > 0.008f) g_cam = g_wld_cam;
                else g_cam = tmp;
                g_cam_valid = 1;
                g_st_sky++;
                if (!g_sky_ord) g_sky_ord = g_world_seen ? 2 : 1;
                if (g_st_sky == 1 || g_st_sky == 30 || g_st_sky == 180 ||
                    (g_cam_logged < 4 && g_vp_w != g_last_sky_w)) {
                    g_cam_logged++;
                    g_last_sky_w = g_vp_w;
                    char msg[320];
                    snprintf(msg, sizeof(msg),
                             "sky#%u vp=%dx%d r=(%.2f,%.2f,%.2f) u=(%.2f,%.2f,%.2f) f=(%.2f,%.2f,%.2f) fx=%.2f fy=%.2f t=(%.2f,%.2f,%.2f,%.2f)",
                             g_st_sky, g_vp_w, g_vp_h,
                             g_cam.r[0], g_cam.r[1], g_cam.r[2],
                             g_cam.u[0], g_cam.u[1], g_cam.u[2],
                             g_cam.f[0], g_cam.f[1], g_cam.f[2],
                             g_cam.fx, g_cam.fy, val[12], val[13], val[14], val[15]);
                    glog(msg);
                }
            }
        } else {
            g_st_sky_skip++;
        }
    } else if (g_shadow_mode > 0 && is_recv_role(pr->role)) {
        if (!g_world_logged && pr->role == ROLE_WORLD && pr->is_persp) {
            g_world_logged = 1;
            ensure_vp();
            char msg[260];
            snprintf(msg, sizeof(msg),
                     "wmvp vp=%dx%d r0=(%.2f,%.2f,%.2f,%.2f) r3=(%.2f,%.2f,%.2f,%.2f)",
                     g_vp_w, g_vp_h,
                     val[0], val[4], val[8], val[12],
                     val[3], val[7], val[11], val[15]);
            glog(msg);
        }
        int on = (g_sh_ready && g_cam_valid && pr->is_persp && g_eff_sh_str > 0.005f);
        int far_on = (on && g_sh_far_on && g_sh_far_ready);
        if (pr->loc_sh_on >= 0) C_ORIG(Uniform1f, pr->loc_sh_on, on ? 1.0f : 0.0f);
        int fog_on = (g_fog_on && g_cam_valid && pr->is_persp && g_fog_density > 0.005f);
        if (pr->loc_sh_far_on >= 0) C_ORIG(Uniform1f, pr->loc_sh_far_on, far_on ? 1.0f : 0.0f);
        if (pr->loc_fog_on >= 0) C_ORIG(Uniform1f, pr->loc_fog_on, fog_on ? 1.0f : 0.0f);
    {
        const float *sv = g_live_sun_valid ? g_live_sun : g_sun_dir;
        float sx = sv[0], sy = sv[1], sz = sv[2];
        if (g_sh_sun_flip) { sx = -sx; sy = -sy; sz = -sz; }
        else if (g_sh_auto_flip_neg && sz < -0.02f) { sx = -sx; sy = -sy; sz = -sz; }
        if (sz > 0.02f && sz < 0.06f) sz = 0.06f;
        float sl = gf_sqrt(sx * sx + sy * sy + sz * sz);
        if (sl > 1e-4f) { sx /= sl; sy /= sl; sz /= sl; }
        else { sx = 0.42f; sy = 0.58f; sz = 0.70f; }
        if (pr->loc_sun_dir >= 0) C_ORIG(Uniform3f, pr->loc_sun_dir, sx, sy, sz);
    }
    if (pr->loc_rt_fx >= 0) glUniform4f(pr->loc_rt_fx, g_gi_str, g_scat_str, g_grade_str, g_sh_lift);
    if (pr->loc_refl_fx >= 0) glUniform4f(pr->loc_refl_fx, g_spec_str, g_spec_gloss, g_fres_str, g_ice_grade);
    if (pr->loc_color_fx >= 0) glUniform4f(pr->loc_color_fx, g_brightness, g_contrast, g_gamma, g_saturation);
    if (pr->role == ROLE_WORLD && pr->is_persp) live_cam_from_mvp(pr->role, val);
    if (pr->loc_cam_f >= 0 || pr->loc_cam_r >= 0 || pr->loc_cam_u >= 0) {
        if (g_cam_valid && gf_abs(g_cam.fx) > 1e-4f && gf_abs(g_cam.fy) > 1e-4f) {
            float inv_fx = 1.0f / g_cam.fx;
            float inv_fy = 1.0f / g_cam.fy;
            if (pr->loc_cam_f >= 0) C_ORIG(Uniform3f, pr->loc_cam_f, g_cam.f[0], g_cam.f[1], g_cam.f[2]);
            if (pr->loc_cam_r >= 0) C_ORIG(Uniform3f, pr->loc_cam_r, g_cam.r[0] * inv_fx, g_cam.r[1] * inv_fx, g_cam.r[2] * inv_fx);
            if (pr->loc_cam_u >= 0) C_ORIG(Uniform3f, pr->loc_cam_u, g_cam.u[0] * inv_fy, g_cam.u[1] * inv_fy, g_cam.u[2] * inv_fy);
        } else {
            if (pr->loc_cam_f >= 0) C_ORIG(Uniform3f, pr->loc_cam_f, 0.0f, 1.0f, 0.0f);
            if (pr->loc_cam_r >= 0) C_ORIG(Uniform3f, pr->loc_cam_r, 0.0f, 0.0f, 0.0f);
            if (pr->loc_cam_u >= 0) C_ORIG(Uniform3f, pr->loc_cam_u, 0.0f, 0.0f, 0.0f);
        }
    }
        if (g_cam_valid && pr->is_persp && pr->loc_to_sh >= 0) {
            build_to_shadow(val, pr->last_to_sh, pr->role == ROLE_WORLD);
            C_ORIG(UniformMatrix4fv, pr->loc_to_sh, 1, GL_FALSE, pr->last_to_sh);
        }
        if (g_cam_valid && pr->is_persp && pr->loc_to_sh_far >= 0 && g_sh_far_on && g_sh_far_ready) {
            float to_sh_far[16];
            build_to_shadow_far(val, to_sh_far, 1);
            C_ORIG(UniformMatrix4fv, pr->loc_to_sh_far, 1, GL_FALSE, to_sh_far);
        }
    }
}

struct SunVote {
    float dir[3];
    int weight;
    int is_world;
    GLuint prog;
    int role;
};
static struct SunVote g_vote_b[8];
static int g_vote_cnt = 0;
static int g_vote_has = 0;
static uint32_t g_vote_frame = 0;
static float g_sun_jump_v[3];
static int g_sun_jump_cnt = 0;
static uint32_t g_sun_jump_last_frame = 0;
static int g_sun_pick_logs = 0;
static int g_sun_skip_logs = 0;

static void apply_sun_vote(const float v[3], GLuint prog, int role, int weight, int force_now) {
    if (!g_live_sun_valid || force_now) {
        g_live_sun[0] = v[0]; g_live_sun[1] = v[1]; g_live_sun[2] = v[2];
        g_live_sun_valid = 1;
        g_sun_jump_cnt = 0;
        if (g_sun_pick_logs < 24) {
            g_sun_pick_logs++;
            char pmsg[180];
            snprintf(pmsg, sizeof(pmsg),
                     "sun-pick p=%u r=%d w=%d v=(%.3f,%.3f,%.3f)",
                     prog, role, weight, v[0], v[1], v[2]);
            glog(pmsg);
        }
        return;
    }

    if (gf_dot3(g_live_sun, v) < 0.90f) {
        if (g_sun_jump_cnt == 0 || gf_dot3(g_sun_jump_v, v) < 0.96f) {
            g_sun_jump_v[0] = v[0]; g_sun_jump_v[1] = v[1]; g_sun_jump_v[2] = v[2];
            g_sun_jump_cnt = 1;
            g_sun_jump_last_frame = g_frame_id;
        } else if (g_sun_jump_last_frame != g_frame_id) {
            g_sun_jump_last_frame = g_frame_id;
            g_sun_jump_cnt++;
            if (g_sun_jump_cnt >= 6) {
                g_live_sun[0] = v[0]; g_live_sun[1] = v[1]; g_live_sun[2] = v[2];
                g_sun_jump_cnt = 0;
                if (g_sun_pick_logs < 24) {
                    g_sun_pick_logs++;
                    char pmsg[180];
                    snprintf(pmsg, sizeof(pmsg),
                             "sun-pick(jump) p=%u r=%d w=%d v=(%.3f,%.3f,%.3f)",
                             prog, role, weight, v[0], v[1], v[2]);
                    glog(pmsg);
                }
            }
        }
    } else {
        static uint32_t s_sun_sm_f = 0xFFFFFFFFu;
        float prev_dot = gf_dot3(g_live_sun, v);
        if (prev_dot >= 0.9995f) {
            g_live_sun[0] = v[0]; g_live_sun[1] = v[1]; g_live_sun[2] = v[2];
        } else if (s_sun_sm_f != g_frame_id) {
            float b[3] = {
                g_live_sun[0] * 0.94f + v[0] * 0.06f,
                g_live_sun[1] * 0.94f + v[1] * 0.06f,
                g_live_sun[2] * 0.94f + v[2] * 0.06f
            };
            if (gf_norm3(b) > 1e-4f) {
                g_live_sun[0] = b[0]; g_live_sun[1] = b[1]; g_live_sun[2] = b[2];
            }
            s_sun_sm_f = g_frame_id;
        }
        g_sun_jump_cnt = 0;
        if (prev_dot < 0.9990f && g_sun_pick_logs < 24) {
            g_sun_pick_logs++;
            char pmsg[180];
            snprintf(pmsg, sizeof(pmsg),
                     "sun-pick p=%u r=%d w=%d v=(%.3f,%.3f,%.3f)",
                     prog, role, weight, v[0], v[1], v[2]);
            glog(pmsg);
        }
    }
}

static void finalize_sun_vote(void) {
    if (g_vote_cnt <= 0) return;
    int best_i = 0;
    int best_score = -1;
    for (int i = 0; i < g_vote_cnt; i++) {
        int score = g_vote_b[i].weight;
        if (g_vote_b[i].is_world && score >= 8) score += 1000;
        if (score > best_score) {
            best_score = score;
            best_i = i;
        }
    }
    struct SunVote *w = &g_vote_b[best_i];
    apply_sun_vote(w->dir, w->prog, w->role, w->weight, 0);
}

static GLuint g_xf_prog[8];
static float g_xf_last_raw[8][3];
static int g_xf_cnt = 0;
static int g_xf_logs = 0;

static void capture_main_light(GLuint prog, const struct ProgRec *pr, float x, float y, float z) {
    if (!g_cfg_enabled || g_in_sh_pass || !g_cam_valid || !pr) return;
    if (gf_abs(g_cam.fx) < 1e-4f || gf_abs(g_cam.fy) < 1e-4f) return;
    float l2 = x * x + y * y + z * z;
    if (l2 < 1e-4f) return;
    int role = (int)pr->role;
    int is_sk = pr->is_skinned;
    if (role == ROLE_IGNORE || role == ROLE_SKY) return;

    if (g_vp_w < 400 || g_vp_h < 240 || (g_max_vp_w >= 400 && g_vp_w * 2 < g_max_vp_w)) {
        if (g_sun_skip_logs < 8) {
            g_sun_skip_logs++;
            char smsg[180];
            snprintf(smsg, sizeof(smsg), "sun-skip(vp) p=%u r=%d sk=%d vp=%dx%d maxw=%d", prog, role, is_sk, g_vp_w, g_vp_h, g_max_vp_w);
            glog(smsg);
        }
        return;
    }
    if (glIsEnabled(GL_SCISSOR_TEST)) {
        GLint sc[4] = {0, 0, 0, 0};
        glGetIntegerv(GL_SCISSOR_BOX, sc);
        if (sc[2] < 400 || sc[3] < 240 || (g_max_vp_w >= 400 && sc[2] * 2 < g_max_vp_w)) {
            if (g_sun_skip_logs < 8) {
                g_sun_skip_logs++;
                char smsg[180];
                snprintf(smsg, sizeof(smsg), "sun-skip(sc) p=%u r=%d sk=%d sc=%dx%d maxw=%d", prog, role, is_sk, sc[2], sc[3], g_max_vp_w);
                glog(smsg);
            }
            return;
        }
    }

    float camrel[16];
    build_camrel(pr->last_mvp, camrel);
    float c0[3] = { camrel[0], camrel[1], camrel[2] };
    float c1[3] = { camrel[4], camrel[5], camrel[6] };
    float c2[3] = { camrel[8], camrel[9], camrel[10] };
    float lc0 = gf_dot3(c0, c0), lc1 = gf_dot3(c1, c1), lc2 = gf_dot3(c2, c2);
    float lmin = lc0 < lc1 ? lc0 : lc1;
    if (lc2 < lmin) lmin = lc2;
    float lmax = lc0 > lc1 ? lc0 : lc1;
    if (lc2 > lmax) lmax = lc2;
    if (lmin < 1e-6f || lmax > lmin * 2.25f) return;

    float wx = c0[0] * x + c1[0] * y + c2[0] * z;
    float wy = c0[1] * x + c1[1] * y + c2[1] * z;
    float wz = c0[2] * x + c1[2] * y + c2[2] * z;
    float wl2 = wx * wx + wy * wy + wz * wz;
    if (wl2 < 1e-6f) return;
    float invw = 1.0f / gf_sqrt(wl2);
    float n[3] = { wx * invw, wy * invw, wz * invw };
    if (g_sh_auto_flip_neg && n[2] < -0.02f) {
        n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2];
    }

    float invr = 1.0f / gf_sqrt(l2);
    float rn[3] = { x * invr, y * invr, z * invr };

    int seen = 0;
    for (int i = 0; i < g_light_seen_cnt; i++) {
        if (g_light_seen_prog[i] == prog) { seen = 1; break; }
    }
    if (!seen && g_light_seen_cnt < 6) {
        g_light_seen_prog[g_light_seen_cnt++] = prog;
        g_light_logged = 1;
        GLint fbo = 0;
        glGetIntegerv(GL_FRAMEBUFFER_BINDING, &fbo);
        char msg[240];
        snprintf(msg, sizeof(msg),
                 "game mainLightDir p=%u r=%d sk=%d vp=%dx%d fbo=%d raw=(%.3f,%.3f,%.3f) wld=(%.3f,%.3f,%.3f)",
                 prog, role, is_sk, g_vp_w, g_vp_h, (int)fbo, x, y, z, n[0], n[1], n[2]);
        glog(msg);
    }

    if (g_xf_logs < 12) {
        int xi = -1;
        for (int i = 0; i < g_xf_cnt; i++) {
            if (g_xf_prog[i] == prog) { xi = i; break; }
        }
        if (xi < 0 && g_xf_cnt < 8) {
            xi = g_xf_cnt++;
            g_xf_prog[xi] = prog;
            g_xf_last_raw[xi][0] = rn[0];
            g_xf_last_raw[xi][1] = rn[1];
            g_xf_last_raw[xi][2] = rn[2];
        } else if (xi >= 0 && gf_dot3(g_xf_last_raw[xi], rn) < 0.96f) {
            g_xf_last_raw[xi][0] = rn[0];
            g_xf_last_raw[xi][1] = rn[1];
            g_xf_last_raw[xi][2] = rn[2];
            g_xf_logs++;
            char xmsg[200];
            snprintf(xmsg, sizeof(xmsg),
                     "sun-xform p=%u r=%d raw=(%.3f,%.3f,%.3f) -> wld=(%.3f,%.3f,%.3f)",
                     prog, role, rn[0], rn[1], rn[2], n[0], n[1], n[2]);
            glog(xmsg);
        }
    }

    if (!g_vote_has || g_vote_frame != g_frame_id) {
        if (g_vote_has) finalize_sun_vote();
        g_vote_has = 1;
        g_vote_frame = g_frame_id;
        g_vote_cnt = 0;
    }

    int is_world = (role == ROLE_WORLD) ? 1 : 0;
    int wt = is_world ? 4 : 1;
    for (int i = 0; i < g_vote_cnt; i++) {
        if (gf_dot3(g_vote_b[i].dir, n) > 0.996f) {
            g_vote_b[i].weight += wt;
            if (is_world && !g_vote_b[i].is_world) {
                g_vote_b[i].is_world = 1;
                g_vote_b[i].prog = prog;
                g_vote_b[i].role = role;
            }
            if (!g_live_sun_valid) apply_sun_vote(n, prog, role, g_vote_b[i].weight, 1);
            return;
        }
    }
    if (g_vote_cnt < 8) {
        struct SunVote *b = &g_vote_b[g_vote_cnt++];
        b->dir[0] = n[0]; b->dir[1] = n[1]; b->dir[2] = n[2];
        b->weight = wt;
        b->is_world = is_world;
        b->prog = prog;
        b->role = role;
        if (!g_live_sun_valid) apply_sun_vote(n, prog, role, wt, 1);
    }
}

static void hook_Uniform3fv(GLint loc, GLsizei count, const GLfloat *val) {
    C_ORIG(Uniform3fv, loc, count, val);
    if (!g_in_sh_pass && g_cfg_enabled && val && count == 1 && g_cur_prog) {
        struct ProgRec *pr = prog_slot(g_cur_prog);
        if (loc == pr->loc_main_light && pr->loc_main_light >= 0) {
            float l2 = val[0] * val[0] + val[1] * val[1] + val[2] * val[2];
            if (l2 >= 1e-4f) {
                pr->raw_light[0] = val[0]; pr->raw_light[1] = val[1]; pr->raw_light[2] = val[2];
                pr->has_raw_light = 1;
            }
        }
    }
}

static void hook_Uniform3f(GLint loc, GLfloat x, GLfloat y, GLfloat z) {
    C_ORIG(Uniform3f, loc, x, y, z);
    if (!g_in_sh_pass && g_cfg_enabled && g_cur_prog) {
        struct ProgRec *pr = prog_slot(g_cur_prog);
        if (loc == pr->loc_main_light && pr->loc_main_light >= 0) {
            float l2 = x * x + y * y + z * z;
            if (l2 >= 1e-4f) {
                pr->raw_light[0] = x; pr->raw_light[1] = y; pr->raw_light[2] = z;
                pr->has_raw_light = 1;
            }
        }
    }
}

static void hook_Uniform1i(GLint loc, GLint v) {
    C_ORIG(Uniform1i, loc, v);
    if (!g_in_sh_pass && g_cur_prog && v >= 0 && v < 8) {
        struct ProgRec *pr = prog_slot(g_cur_prog);
        if (pr->uv_queried && loc == pr->loc_diff && pr->loc_diff >= 0)
            pr->diff_unit = v;
    }
}
static void hook_Uniform1f(GLint loc, GLfloat v) { C_ORIG(Uniform1f, loc, v); }

static void hook_VertexAttribPointer(GLuint idx, GLint sz, GLenum ty, GLboolean nm, GLsizei st, const void *ptr) {
    C_ORIG(VertexAttribPointer, idx, sz, ty, nm, st, ptr);
    if (!g_in_sh_pass && idx < MAX_ATTR) {
        g_attr[idx].vbo = g_cur_vbo; g_attr[idx].size = sz;
        g_attr[idx].type = ty; g_attr[idx].norm = nm;
        g_attr[idx].stride = st; g_attr[idx].ptr = ptr;
    }
}
static void hook_EnableVertexAttribArray(GLuint idx) {
    C_ORIG(EnableVertexAttribArray, idx);
    if (!g_in_sh_pass && idx < MAX_ATTR) g_attr[idx].enabled = 1;
}
static void hook_DisableVertexAttribArray(GLuint idx) {
    C_ORIG(DisableVertexAttribArray, idx);
    if (!g_in_sh_pass && idx < MAX_ATTR) g_attr[idx].enabled = 0;
}
static void hook_BindBuffer(GLenum target, GLuint buf) {
    C_ORIG(BindBuffer, target, buf);
    if (!g_in_sh_pass) {
        if (target == GL_ARRAY_BUFFER) g_cur_vbo = buf;
        else if (target == GL_ELEMENT_ARRAY_BUFFER) g_cur_ebo = buf;
    }
}
static void invalidate_buf(GLuint buf, int is_del) {
    if (!buf) return;
    for (int i = 0; i < g_rec_cnt; i++) {
        if (g_rec[i].valid && (g_rec[i].vbo == buf || g_rec[i].ebo == buf)) {
            g_rec[i].valid = 0;
            if (is_del) g_st_inv_del++; else g_st_inv_bd++;
        }
    }
}
static void hook_BufferData(GLenum target, GLsizeiptr size, const void *data, GLenum usage) {
    C_ORIG(BufferData, target, size, data, usage);
    if (!g_in_sh_pass) {
        if (target == GL_ARRAY_BUFFER) invalidate_buf(g_cur_vbo, 0);
        else if (target == GL_ELEMENT_ARRAY_BUFFER) invalidate_buf(g_cur_ebo, 0);
    }
}
static void hook_DeleteBuffers(GLsizei n, const GLuint *bufs) {
    if (!g_in_sh_pass && bufs) {
        for (GLsizei i = 0; i < n; i++) invalidate_buf(bufs[i], 1);
    }
    C_ORIG(DeleteBuffers, n, bufs);
}
static void hook_ActiveTexture(GLenum tex) {
    C_ORIG(ActiveTexture, tex);
    if (!g_in_sh_pass) g_active_tex = tex;
}
#ifndef GL_TEXTURE_MAX_ANISOTROPY_EXT
#define GL_TEXTURE_MAX_ANISOTROPY_EXT 0x84FE
#endif
#ifndef GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT
#define GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT 0x84FF
#endif
#define AF_BIT_WORDS 2048

static void (*g_orig_TexParameteri)(GLenum, GLenum, GLint) = NULL;
static int g_af_inited = 0;
static int g_af_ok = 0;
static float g_af_eff = 1.0f;
static uint32_t g_af_done[AF_BIT_WORDS];
static uint32_t g_af_near[AF_BIT_WORDS];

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
        char amsg[128];
        snprintf(amsg, sizeof(amsg), "aniso-init ok=%d max=%.1f use=%.1f", g_af_ok, (float)max_a, g_af_eff);
        glog(amsg);
    } else {
        char amsg[96];
        snprintf(amsg, sizeof(amsg), "aniso-init ok=0 req=%d", g_aniso);
        glog(amsg);
    }
}

static void hook_TexParameteri(GLenum target, GLenum pname, GLint param) {
    if (g_orig_TexParameteri) g_orig_TexParameteri(target, pname, param);
    else glTexParameteri(target, pname, param);
    if (!g_cfg_enabled || g_in_sh_pass || target != GL_TEXTURE_2D || pname != GL_TEXTURE_MIN_FILTER) return;
    GLuint tex = (g_active_tex >= GL_TEXTURE0 && g_active_tex < GL_TEXTURE0 + 8)
                 ? g_bound_tex[g_active_tex - GL_TEXTURE0] : 0;
    if (!tex || tex == g_sh_tex || tex == g_sh_far_tex || tex >= AF_BIT_WORDS * 32u) return;
    if (param == GL_NEAREST) {
        g_af_near[tex >> 5] |= (1u << (tex & 31));
        if (g_af_ok && (g_af_done[tex >> 5] & (1u << (tex & 31)))) {
            g_af_done[tex >> 5] &= ~(1u << (tex & 31));
            glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MAX_ANISOTROPY_EXT, 1.0f);
        }
    } else if (param == GL_LINEAR_MIPMAP_LINEAR || param == GL_LINEAR_MIPMAP_NEAREST ||
               param == GL_NEAREST_MIPMAP_LINEAR || param == GL_NEAREST_MIPMAP_NEAREST) {
        g_af_near[tex >> 5] &= ~(1u << (tex & 31));
        init_aniso_once();
        if (g_af_ok) {
            g_af_done[tex >> 5] |= (1u << (tex & 31));
            glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MAX_ANISOTROPY_EXT, g_af_eff);
        }
    }
}

typedef unsigned int GfxEGLBoolean;
typedef int32_t GfxEGLint;
typedef void *GfxEGLDisplay;
typedef void *GfxEGLConfig;
typedef void *GfxEGLSurface;
#define GFX_EGL_SAMPLE_BUFFERS 0x3032
#define GFX_EGL_SAMPLES        0x3031
#define GFX_EGL_NONE           0x3038

static GfxEGLBoolean (*g_orig_eglChooseConfig)(GfxEGLDisplay, const GfxEGLint *, GfxEGLConfig *, GfxEGLint, GfxEGLint *) = NULL;
static GfxEGLBoolean (*g_orig_eglSwapBuffers)(GfxEGLDisplay, GfxEGLSurface) = NULL;
static int g_egl_cfg_logs = 0;
static int g_egl_swap_cnt = 0;

static GfxEGLBoolean hook_eglChooseConfig(GfxEGLDisplay dpy, const GfxEGLint *attrib_list,
                                          GfxEGLConfig *configs, GfxEGLint config_size,
                                          GfxEGLint *num_config) {
    if (!g_orig_eglChooseConfig) return 0;
    if (g_cfg_enabled && g_msaa > 0 && attrib_list && num_config) {
        GfxEGLint tries[2] = { g_msaa, (g_msaa > 2) ? 2 : 0 };
        for (int ti = 0; ti < 2; ti++) {
            int smp = tries[ti];
            if (smp <= 0) continue;
            GfxEGLint buf[64];
            int n = 0;
            for (int i = 0; i < 56 && attrib_list[i] != GFX_EGL_NONE; i += 2) {
                if (attrib_list[i] == GFX_EGL_SAMPLE_BUFFERS || attrib_list[i] == GFX_EGL_SAMPLES) continue;
                buf[n++] = attrib_list[i];
                buf[n++] = attrib_list[i + 1];
            }
            buf[n++] = GFX_EGL_SAMPLE_BUFFERS; buf[n++] = 1;
            buf[n++] = GFX_EGL_SAMPLES;        buf[n++] = smp;
            buf[n++] = GFX_EGL_NONE;
            *num_config = 0;
            GfxEGLBoolean ok = g_orig_eglChooseConfig(dpy, buf, configs, config_size, num_config);
            if (ok && *num_config > 0) {
                if (g_egl_cfg_logs < 4) {
                    g_egl_cfg_logs++;
                    char emsg[128];
                    snprintf(emsg, sizeof(emsg), "aa-msaa chosen samples=%d cfg_n=%d", smp, (int)*num_config);
                    glog(emsg);
                }
                return ok;
            }
        }
    }
    GfxEGLBoolean ok = g_orig_eglChooseConfig(dpy, attrib_list, configs, config_size, num_config);
    if (g_egl_cfg_logs < 4) {
        g_egl_cfg_logs++;
        char emsg[128];
        snprintf(emsg, sizeof(emsg), "aa-msaa fallback orig ok=%d n=%d", (int)ok, num_config ? (int)*num_config : -1);
        glog(emsg);
    }
    return ok;
}

static GLuint g_mb_prog = 0, g_mb_tex = 0, g_mb_vbo = 0;
static GLint g_mb_loc_tex = -1, g_mb_loc_vel = -1, g_mb_loc_rad = -1;
static GLint g_mb_loc_lat = -1, g_mb_loc_edge = -1;
static float g_mb_ema_f = 0.0f, g_mb_ema_r = 0.0f;
static int g_mb_hold = 0;
static int g_mb_w = 0, g_mb_h = 0, g_mb_broken = 0, g_mb_has_prev = 0;
static int g_mb_alloc_cnt = 0;
static struct CamBasis g_mb_prev_cam;

static int mb_init_gl(void) {
    if (g_mb_prog && g_mb_vbo) return 1;
    if (g_mb_broken) return 0;
    if (!g_orig_ShaderSource || !g_orig_CompileShader || !g_orig_AttachShader ||
        !g_orig_LinkProgram || !g_orig_UseProgram || !g_orig_BufferData || !g_orig_BindBuffer)
        return 0;

    static const char *vs_src =
        "attribute vec2 aPos;\n"
        "varying vec2 vUv;\n"
        "void main() {\n"
        "  vUv = aPos * 0.5 + vec2(0.5);\n"
        "  gl_Position = vec4(aPos, 0.0, 1.0);\n"
        "}\n";
    static const char *fs_src =
        "precision mediump float;\n"
        "uniform sampler2D uTex;\n"
        "uniform vec2 uVel;\n"
        "uniform float uRad;\n"
        "uniform vec2 uLat;\n"
        "uniform float uEdge;\n"
        "varying vec2 vUv;\n"
        "void main() {\n"
        "  vec2 q = vUv - vec2(0.5);\n"
        "  float ed = smoothstep(uEdge, 0.68, length(q * vec2(1.30, 0.85)));\n"
        "  vec2 dir = uVel + (q * uRad + uLat) * ed;\n"
        "  float m = length(dir);\n"
        "  if (m < 0.0008) {\n"
        "    gl_FragColor = vec4(texture2D(uTex, vUv).rgb, 1.0);\n"
        "  } else {\n"
        "    if (m > 0.036) dir *= (0.036 / m);\n"
        "    vec2 mn = vec2(0.001), mx = vec2(0.999);\n"
        "    vec3 c = texture2D(uTex, vUv).rgb * 0.24;\n"
        "    c += (texture2D(uTex, clamp(vUv - dir * 0.333, mn, mx)).rgb\n"
        "        + texture2D(uTex, clamp(vUv + dir * 0.333, mn, mx)).rgb) * 0.17;\n"
        "    c += (texture2D(uTex, clamp(vUv - dir * 0.667, mn, mx)).rgb\n"
        "        + texture2D(uTex, clamp(vUv + dir * 0.667, mn, mx)).rgb) * 0.13;\n"
        "    c += (texture2D(uTex, clamp(vUv - dir, mn, mx)).rgb\n"
        "        + texture2D(uTex, clamp(vUv + dir, mn, mx)).rgb) * 0.08;\n"
        "    gl_FragColor = vec4(c, 1.0);\n"
        "  }\n"
        "}\n";

    GLint ok = 0;
    GLuint vs = glCreateShader(GL_VERTEX_SHADER);
    C_ORIG(ShaderSource, vs, 1, &vs_src, NULL);
    C_ORIG(CompileShader, vs);
    glGetShaderiv(vs, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char logb[256] = {0};
        glGetShaderInfoLog(vs, sizeof(logb) - 1, NULL, logb);
        char msg[320];
        snprintf(msg, sizeof(msg), "mb-compile vs FAIL: %s", logb);
        glog(msg);
        glDeleteShader(vs);
        g_mb_broken = 1;
        return 0;
    }

    GLuint fs = glCreateShader(GL_FRAGMENT_SHADER);
    C_ORIG(ShaderSource, fs, 1, &fs_src, NULL);
    C_ORIG(CompileShader, fs);
    glGetShaderiv(fs, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char logb[256] = {0};
        glGetShaderInfoLog(fs, sizeof(logb) - 1, NULL, logb);
        char msg[320];
        snprintf(msg, sizeof(msg), "mb-compile fs FAIL: %s", logb);
        glog(msg);
        glDeleteShader(vs);
        glDeleteShader(fs);
        g_mb_broken = 1;
        return 0;
    }

    GLuint pg = glCreateProgram();
    C_ORIG(AttachShader, pg, vs);
    C_ORIG(AttachShader, pg, fs);
    glBindAttribLocation(pg, 0, "aPos");
    C_ORIG(LinkProgram, pg);
    glGetProgramiv(pg, GL_LINK_STATUS, &ok);
    glDeleteShader(vs);
    glDeleteShader(fs);
    if (!ok) {
        char logb[256] = {0};
        glGetProgramInfoLog(pg, sizeof(logb) - 1, NULL, logb);
        char msg[320];
        snprintf(msg, sizeof(msg), "mb-link FAIL: %s", logb);
        glog(msg);
        g_mb_broken = 1;
        return 0;
    }

    g_mb_prog = pg;
    g_mb_loc_tex = glGetUniformLocation(pg, "uTex");
    g_mb_loc_vel = glGetUniformLocation(pg, "uVel");
    g_mb_loc_rad = glGetUniformLocation(pg, "uRad");
    g_mb_loc_lat = glGetUniformLocation(pg, "uLat");
    g_mb_loc_edge = glGetUniformLocation(pg, "uEdge");

    static const float quad[8] = { -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f };
    GLint prev_vbo = 0;
    glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &prev_vbo);
    glGenBuffers(1, &g_mb_vbo);
    C_ORIG(BindBuffer, GL_ARRAY_BUFFER, g_mb_vbo);
    C_ORIG(BufferData, GL_ARRAY_BUFFER, sizeof(quad), quad, GL_STATIC_DRAW);
    C_ORIG(BindBuffer, GL_ARRAY_BUFFER, (GLuint)prev_vbo);

    char msg[160];
    snprintf(msg, sizeof(msg), "mb-init OK cam=%.2f spd=%.2f edge=%.2f", g_mb_str, g_mb_speed, g_mb_edge);
    glog(msg);
    return 1;
}

static void mb_apply_pass(void) {
    if (!g_cfg_enabled || g_in_sh_pass || g_mb_broken || (g_mb_str <= 0.005f && g_mb_speed <= 0.005f)) return;
    if (!g_cam_valid || g_max_vp_w < 400 || g_max_vp_h < 240) return;
    if (g_frame_id == 0 || g_mb_last_f == g_frame_id) return;
    g_mb_last_f = g_frame_id;

    if (!g_mb_has_prev) {
        g_mb_prev_cam = g_cam;
        g_mb_has_prev = 1;
        return;
    }

    float fdot = g_cam.f[0] * g_mb_prev_cam.f[0] +
                 g_cam.f[1] * g_mb_prev_cam.f[1] +
                 g_cam.f[2] * g_mb_prev_cam.f[2];
    float dfx = g_cam.f[0] - g_mb_prev_cam.f[0];
    float dfy = g_cam.f[1] - g_mb_prev_cam.f[1];
    float dfz = g_cam.f[2] - g_mb_prev_cam.f[2];
    g_mb_prev_cam = g_cam;

    if (fdot < 0.50f || gf_abs(g_cam.fx) < 1e-4f || gf_abs(g_cam.fy) < 1e-4f) return;

    float vx = 0.0f, vy = 0.0f, vmag = 0.0f;
    if (g_mb_str > 0.005f) {
        vx = -(dfx * g_cam.r[0] + dfy * g_cam.r[1] + dfz * g_cam.r[2]) * g_cam.fx * 0.5f * g_mb_str;
        vy = -(dfx * g_cam.u[0] + dfy * g_cam.u[1] + dfz * g_cam.u[2]) * g_cam.fy * 0.5f * g_mb_str;
        vmag = gf_sqrt(vx * vx + vy * vy);
        if (vmag < 0.0012f) { vx = 0.0f; vy = 0.0f; vmag = 0.0f; }
    }

    float vlen = gf_sqrt(g_dp_vel[0] * g_dp_vel[0] + g_dp_vel[1] * g_dp_vel[1] + g_dp_vel[2] * g_dp_vel[2]);
    if (vlen > 0.03f && vlen < 3.5f) {
        float vf = g_dp_vel[0] * g_cam.f[0] + g_dp_vel[1] * g_cam.f[1] + g_dp_vel[2] * g_cam.f[2];
        float vr = g_dp_vel[0] * g_cam.r[0] + g_dp_vel[1] * g_cam.r[1] + g_dp_vel[2] * g_cam.r[2];
        g_mb_ema_f = g_mb_ema_f * 0.62f + vf * 0.38f;
        g_mb_ema_r = g_mb_ema_r * 0.62f + vr * 0.38f;
        g_mb_hold = 4;
    } else if (g_mb_hold > 0) {
        g_mb_hold--;
    } else {
        g_mb_ema_f *= 0.70f;
        g_mb_ema_r *= 0.70f;
    }

    float cam_calm = 1.0f;
    if (g_mb_str <= 0.005f) {
        if (fdot < 0.992f) cam_calm = 0.0f;
        else if (fdot < 0.999f) cam_calm = (fdot - 0.992f) / 0.007f;
    }
    float rad = 0.0f, lat_x = 0.0f;
    if (g_mb_speed > 0.005f && cam_calm > 0.01f) {
        rad = gf_abs(g_mb_ema_f) * 0.065f * g_mb_speed * cam_calm;
        if (rad > 0.048f) rad = 0.048f;
        lat_x = g_mb_ema_r * 0.024f * g_mb_speed * cam_calm;
        if (lat_x > 0.028f) lat_x = 0.028f;
        if (lat_x < -0.028f) lat_x = -0.028f;
    }
    if (vmag < 0.0012f && rad < 0.0012f && gf_abs(lat_x) < 0.0008f) return;
    if (!g_orig_Uniform1i || !g_orig_ActiveTexture || !g_orig_BindTexture ||
        !g_orig_TexParameteri || !g_orig_DrawArrays || !g_orig_VertexAttribPointer ||
        !g_orig_EnableVertexAttribArray || !g_orig_DisableVertexAttribArray ||
        !g_orig_Enable || !g_orig_Disable || !g_orig_DepthMask) return;

    g_in_sh_pass = 1;
    init_sys_gl();

    GLint sv_fbo = 0, sv_prog = 0, sv_vbo = 0, sv_at = GL_TEXTURE0, sv_t0 = 0;
    GLint sv_vp[4] = {0, 0, 0, 0};
    GLboolean sv_cm[4] = {1, 1, 1, 1}, sv_dm = 1;
    GLint sv_a0_en = 0, sv_a0_vbo = 0, sv_a0_sz = 0, sv_a0_ty = 0, sv_a0_nm = 0, sv_a0_st = 0;
    void *sv_a0_ptr = NULL;

    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &sv_fbo);
    glGetIntegerv(GL_VIEWPORT, sv_vp);
    glGetIntegerv(GL_CURRENT_PROGRAM, &sv_prog);
    glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &sv_vbo);
    glGetIntegerv(GL_ACTIVE_TEXTURE, &sv_at);
    C_ORIG(ActiveTexture, GL_TEXTURE0);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &sv_t0);
    glGetBooleanv(GL_COLOR_WRITEMASK, sv_cm);
    glGetBooleanv(GL_DEPTH_WRITEMASK, &sv_dm);
    GLboolean e_dt = glIsEnabled(GL_DEPTH_TEST);
    GLboolean e_cf = glIsEnabled(GL_CULL_FACE);
    GLboolean e_bl = glIsEnabled(GL_BLEND);
    GLboolean e_sc = glIsEnabled(GL_SCISSOR_TEST);
    GLboolean e_st = glIsEnabled(GL_STENCIL_TEST);
    GLboolean e_po = glIsEnabled(GL_POLYGON_OFFSET_FILL);
    glGetVertexAttribiv(0, GL_VERTEX_ATTRIB_ARRAY_ENABLED, &sv_a0_en);
    glGetVertexAttribiv(0, GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING, &sv_a0_vbo);
    glGetVertexAttribiv(0, GL_VERTEX_ATTRIB_ARRAY_SIZE, &sv_a0_sz);
    glGetVertexAttribiv(0, GL_VERTEX_ATTRIB_ARRAY_TYPE, &sv_a0_ty);
    glGetVertexAttribiv(0, GL_VERTEX_ATTRIB_ARRAY_NORMALIZED, &sv_a0_nm);
    glGetVertexAttribiv(0, GL_VERTEX_ATTRIB_ARRAY_STRIDE, &sv_a0_st);
    glGetVertexAttribPointerv(0, GL_VERTEX_ATTRIB_ARRAY_POINTER, &sv_a0_ptr);

    if (mb_init_gl()) {
        int use_3d = (g_last_3d_f == g_frame_id && g_last_3d_vp[2] >= 400 && g_last_3d_vp[3] >= 240);
        GLint target_fbo = use_3d ? g_last_3d_fbo : sv_fbo;
        int vx0 = use_3d ? g_last_3d_vp[0] : 0;
        int vy0 = use_3d ? g_last_3d_vp[1] : 0;
        int w = use_3d ? g_last_3d_vp[2] : g_max_vp_w;
        int h = use_3d ? g_last_3d_vp[3] : g_max_vp_h;
        if (sv_fbo != target_fbo) glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)target_fbo);
        if (!g_mb_tex) glGenTextures(1, &g_mb_tex);
        C_ORIG(ActiveTexture, GL_TEXTURE0);
        C_ORIG(BindTexture, GL_TEXTURE_2D, g_mb_tex);
        if (w != g_mb_w || h != g_mb_h) {
            while (glGetError() != GL_NO_ERROR) {}
            C_ORIG(TexParameteri, GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            C_ORIG(TexParameteri, GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            C_ORIG(TexParameteri, GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            C_ORIG(TexParameteri, GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, vx0, vy0, w, h, 0);
            GLenum err = glGetError();
            g_mb_w = w; g_mb_h = h;
            g_mb_alloc_cnt++;
            if (g_mb_alloc_cnt <= 3) {
                char msg[160];
                snprintf(msg, sizeof(msg), "mb-alloc %dx%d@(%d,%d) fbo=%d err=0x%x", w, h, vx0, vy0, (int)target_fbo, (unsigned)err);
                glog(msg);
            }
            if (err != GL_NO_ERROR) g_mb_broken = 1;
        } else {
            glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, vx0, vy0, w, h);
        }

        if (!g_mb_broken) {
            if (g_mb_trig_logs < 6) {
                g_mb_trig_logs++;
                char tm[180];
                snprintf(tm, sizeof(tm), "mb-trig f=%u why=%d r=%d cnt=%d cam=(%.4f,%.4f) rad=%.4f lat=%.4f vlen=%.2f vp=(%d,%d,%d,%d)",
                         g_frame_id, g_mb_trig_why, g_mb_trig_r, g_mb_trig_cnt, vx, vy, rad, lat_x, vlen, vx0, vy0, w, h);
                glog(tm);
            }
            SYS_C(Viewport, vx0, vy0, w, h);
            glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            C_ORIG(DepthMask, GL_FALSE);
            C_ORIG(Disable, GL_DEPTH_TEST);
            C_ORIG(Disable, GL_CULL_FACE);
            C_ORIG(Disable, GL_BLEND);
            C_ORIG(Disable, GL_SCISSOR_TEST);
            C_ORIG(Disable, GL_STENCIL_TEST);
            C_ORIG(Disable, GL_POLYGON_OFFSET_FILL);
            C_ORIG(UseProgram, g_mb_prog);
            if (g_mb_loc_tex >= 0) C_ORIG(Uniform1i, g_mb_loc_tex, 0);
            if (g_mb_loc_vel >= 0) glUniform2f(g_mb_loc_vel, vx, vy);
            if (g_mb_loc_rad >= 0) glUniform1f(g_mb_loc_rad, rad);
            if (g_mb_loc_lat >= 0) glUniform2f(g_mb_loc_lat, lat_x, 0.0f);
            if (g_mb_loc_edge >= 0) glUniform1f(g_mb_loc_edge, g_mb_edge);
            C_ORIG(BindBuffer, GL_ARRAY_BUFFER, g_mb_vbo);
            C_ORIG(EnableVertexAttribArray, 0);
            C_ORIG(VertexAttribPointer, 0, 2, GL_FLOAT, GL_FALSE, 0, (const void *)0);
            C_ORIG(DrawArrays, GL_TRIANGLE_STRIP, 0, 4);
        }
    }

    C_ORIG(BindBuffer, GL_ARRAY_BUFFER, (GLuint)sv_a0_vbo);
    if (sv_a0_sz >= 1 && sv_a0_sz <= 4 && sv_a0_ty != 0 && (sv_a0_vbo != 0 || sv_a0_ptr != NULL)) {
        C_ORIG(VertexAttribPointer, 0, sv_a0_sz, (GLenum)sv_a0_ty, (GLboolean)sv_a0_nm, sv_a0_st, sv_a0_ptr);
    }
    if (sv_a0_en) C_ORIG(EnableVertexAttribArray, 0);
    else C_ORIG(DisableVertexAttribArray, 0);
    C_ORIG(BindBuffer, GL_ARRAY_BUFFER, (GLuint)sv_vbo);
    C_ORIG(UseProgram, (GLuint)sv_prog);
    if (sv_fbo != (g_last_3d_f == g_frame_id && g_last_3d_vp[2] >= 400 && g_last_3d_vp[3] >= 240 ? g_last_3d_fbo : sv_fbo))
        glBindFramebuffer(GL_FRAMEBUFFER, (GLuint)sv_fbo);
    SYS_C(Viewport, sv_vp[0], sv_vp[1], sv_vp[2], sv_vp[3]);
    glColorMask(sv_cm[0], sv_cm[1], sv_cm[2], sv_cm[3]);
    C_ORIG(DepthMask, sv_dm);
    if (e_dt) C_ORIG(Enable, GL_DEPTH_TEST); else C_ORIG(Disable, GL_DEPTH_TEST);
    if (e_cf) C_ORIG(Enable, GL_CULL_FACE); else C_ORIG(Disable, GL_CULL_FACE);
    if (e_bl) C_ORIG(Enable, GL_BLEND); else C_ORIG(Disable, GL_BLEND);
    if (e_sc) C_ORIG(Enable, GL_SCISSOR_TEST); else C_ORIG(Disable, GL_SCISSOR_TEST);
    if (e_st) C_ORIG(Enable, GL_STENCIL_TEST); else C_ORIG(Disable, GL_STENCIL_TEST);
    if (e_po) C_ORIG(Enable, GL_POLYGON_OFFSET_FILL); else C_ORIG(Disable, GL_POLYGON_OFFSET_FILL);
    C_ORIG(ActiveTexture, GL_TEXTURE0);
    C_ORIG(BindTexture, GL_TEXTURE_2D, (GLuint)sv_t0);
    C_ORIG(ActiveTexture, (GLenum)sv_at);
    g_in_sh_pass = 0;
}

static GfxEGLBoolean hook_eglSwapBuffers(GfxEGLDisplay dpy, GfxEGLSurface surf) {
    g_egl_swap_cnt++;
    if (g_egl_swap_cnt == 1) glog("aa-probe eglSwapBuffers hooked & active");
    mb_apply_pass();
    return g_orig_eglSwapBuffers ? g_orig_eglSwapBuffers(dpy, surf) : 0;
}

static void hook_BindTexture(GLenum target, GLuint tex) {
    C_ORIG(BindTexture, target, tex);
    if (!g_in_sh_pass && target == GL_TEXTURE_2D) {
        if (g_active_tex >= GL_TEXTURE0 && g_active_tex < GL_TEXTURE0 + 8)
            g_bound_tex[g_active_tex - GL_TEXTURE0] = tex;
        if (g_active_tex == GL_TEXTURE7 && tex != g_sh_tex)
            g_tex7_dirty = 1;
        if (g_cfg_enabled && g_aniso > 1 && tex > 0 && tex != g_sh_tex && tex != g_sh_far_tex &&
            tex < AF_BIT_WORDS * 32u &&
            !(g_af_done[tex >> 5] & (1u << (tex & 31))) &&
            !(g_af_near[tex >> 5] & (1u << (tex & 31)))) {
            init_aniso_once();
            if (g_af_ok) {
                g_af_done[tex >> 5] |= (1u << (tex & 31));
                glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MAX_ANISOTROPY_EXT, g_af_eff);
            }
        }
    }
}
static void hook_Viewport(GLint x, GLint y, GLsizei w, GLsizei h) {
    C_ORIG(Viewport, x, y, w, h);
    if (!g_in_sh_pass) {
        g_vp_x = x; g_vp_y = y; g_vp_w = w; g_vp_h = h;
        if (w > g_max_vp_w) g_max_vp_w = w;
        if (h > g_max_vp_h) g_max_vp_h = h;
    }
}
static void hook_Enable(GLenum cap) {
    C_ORIG(Enable, cap);
    if (!g_in_sh_pass && cap == GL_BLEND) g_blend = 1;
}
static void hook_Disable(GLenum cap) {
    C_ORIG(Disable, cap);
    if (!g_in_sh_pass && cap == GL_BLEND) g_blend = 0;
}
static void hook_DepthMask(GLboolean flag) {
    C_ORIG(DepthMask, flag);
    if (!g_in_sh_pass) g_depth_mask = flag ? 1 : 0;
}
static void hook_Clear(GLbitfield mask) {
    if (g_cfg_enabled && g_shadow_mode > 0 && !g_in_sh_pass) {
        ensure_vp();
        sync_gl_state_once();
        g_st_clr++;
        if (!(mask & GL_DEPTH_BUFFER_BIT)) g_st_clr_nod++;
        if (g_st_clr == 5 || g_st_clr == 30 || g_st_clr == 120 || g_st_clr == 300) {
            char msg[320];
            snprintf(msg, sizeof(msg),
                     "hb clr=%u nod=%u drw=%u sky=%u(sk=%u) cam=%d rec=%d ok=%u vp=%dx%d max=%dx%d bl=%d dm=%d mk=0x%x sk(vp=%u rl=%u or=%u bl=%u dm=%u ps=%u nv=%u ne=%u) bp=%u rdy=%d",
                     g_st_clr, g_st_clr_nod, g_st_draws, g_st_sky, g_st_sky_skip,
                     g_cam_valid, g_rec_cnt, g_st_rec_ok, g_vp_w, g_vp_h, g_max_vp_w, g_max_vp_h,
                     g_blend, g_depth_mask, (unsigned)mask,
                     g_st_sk_vp, g_st_sk_role, g_st_sk_ortho, g_st_sk_blend, g_st_sk_dmask,
                     g_st_sk_pos, g_st_sk_novbo, g_st_sk_noebo, g_st_bl_pass, g_sh_ready);
            glog(msg);
        }
        if ((mask & GL_DEPTH_BUFFER_BIT) && g_cam_valid && g_rec_cnt >= 3 &&
            g_vp_w >= 400 && g_vp_h >= 240 && g_vp_w * 4 >= g_max_vp_w * 3) {
            run_shadow_pass();
        }
    }
    C_ORIG(Clear, mask);
}

static int ci_has(const char *hay, const char *ndl) {
    if (!hay || !ndl) return 0;
    for (int i = 0; hay[i]; i++) {
        int j = 0;
        while (ndl[j] && hay[i + j]) {
            char a = hay[i + j], b = ndl[j];
            if (a >= 'A' && a <= 'Z') a += 32;
            if (b >= 'A' && b <= 'Z') b += 32;
            if (a != b) break;
            j++;
        }
        if (!ndl[j]) return 1;
    }
    return 0;
}

static void ensure_prog_uv_info(struct ProgRec *pr) {
    if (pr->uv_queried) return;
    pr->uv_queried = 1;
    pr->loc_uv = -1;
    pr->loc_diff = -1;
    pr->diff_unit = 0;
    GLint na = 0, nu = 0;
    glGetProgramiv(pr->prog, GL_ACTIVE_ATTRIBUTES, &na);
    int best_as = -100;
    char best_anm[64] = "";
    for (int i = 0; i < na; i++) {
        char nm[128] = ""; GLsizei nl = 0; GLint asz = 0; GLenum aty = 0;
        glGetActiveAttrib(pr->prog, (GLuint)i, sizeof(nm) - 1, &nl, &asz, &aty, nm);
        if (aty != GL_FLOAT_VEC2) continue;
        GLint loc = glGetAttribLocation(pr->prog, nm);
        if (loc < 0 || loc >= MAX_ATTR || loc == pr->loc_pos) continue;
        int sc = 1;
        if (ci_has(nm, "tex") || ci_has(nm, "uv")) sc += 10;
        if (ci_has(nm, "0")) sc += 5;
        if (ci_has(nm, "1") || ci_has(nm, "2") || ci_has(nm, "lm") || ci_has(nm, "light")) sc -= 6;
        if (sc > best_as) {
            best_as = sc; pr->loc_uv = loc;
            snprintf(best_anm, sizeof(best_anm), "%s", nm);
        }
    }
    glGetProgramiv(pr->prog, GL_ACTIVE_UNIFORMS, &nu);
    int best_us = -100;
    char best_unm[64] = "";
    for (int i = 0; i < nu; i++) {
        char nm[128] = ""; GLsizei nl = 0; GLint usz = 0; GLenum uty = 0;
        glGetActiveUniform(pr->prog, (GLuint)i, sizeof(nm) - 1, &nl, &usz, &uty, nm);
        if (uty != GL_SAMPLER_2D) continue;
        if (ci_has(nm, "shadow") || ci_has(nm, "normal") || ci_has(nm, "bump") ||
            ci_has(nm, "env") || ci_has(nm, "light") || ci_has(nm, "spec") ||
            ci_has(nm, "gloss") || ci_has(nm, "gfx")) continue;
        GLint loc = glGetUniformLocation(pr->prog, nm);
        if (loc < 0) continue;
        int sc = 1;
        if (ci_has(nm, "diff") || ci_has(nm, "albedo") || ci_has(nm, "color") || ci_has(nm, "base")) sc += 10;
        if (ci_has(nm, "tex") || ci_has(nm, "map")) sc += 5;
        if (ci_has(nm, "0")) sc += 3;
        if (sc > best_us) {
            best_us = sc; pr->loc_diff = loc;
            snprintf(best_unm, sizeof(best_unm), "%s", nm);
        }
    }
    if (pr->loc_diff >= 0) {
        GLint u = 0;
        glGetUniformiv(pr->prog, pr->loc_diff, &u);
        if (u >= 0 && u < 8) pr->diff_unit = u;
    }
    char umsg[200];
    snprintf(umsg, sizeof(umsg), "alpha-info p=%u uv=%d(%s) diff=%d(%s) u=%d",
             pr->prog, pr->loc_uv, best_anm, pr->loc_diff, best_unm, pr->diff_unit);
    glog(umsg);
}

static void record_draw(int indexed, GLenum mode, GLsizei count, GLenum type,
                        GLint first, const void *indices) {
    if (!g_cfg_enabled || g_shadow_mode <= 0 || g_in_sh_pass) return;
    g_st_draws++;
    ensure_vp();
    sync_gl_state_once();
    if (g_st_clr == 0 && (g_st_draws == 500 || g_st_draws == 5000)) {
        char msg[260];
        snprintf(msg, sizeof(msg),
                 "hb-noclr drw=%u sky=%u(sk=%u) cam=%d rec=%d vp=%dx%d bl=%d dm=%d role=%d",
                 g_st_draws, g_st_sky, g_st_sky_skip, g_cam_valid, g_rec_cnt,
                 g_vp_w, g_vp_h, g_blend, g_depth_mask,
                 g_cur_prog ? prog_slot(g_cur_prog)->role : -1);
        glog(msg);
    }
    if (!g_cam_valid || !g_cur_prog || count < 3) return;
    if (g_vp_w < 400 || g_vp_h < 240) { g_st_sk_vp++; return; }
    if (!g_depth_mask) { g_st_sk_dmask++; return; }
    struct ProgRec *pr = prog_slot(g_cur_prog);
    if (pr->has_raw_light && pr->has_mvp && pr->is_persp) {
        capture_main_light(g_cur_prog, pr, pr->raw_light[0], pr->raw_light[1], pr->raw_light[2]);
    }
    int is_caster = (pr->role == ROLE_WORLD) ||
                    (g_sh_cast_alpha && pr->role == ROLE_ALPHA) ||
                    (g_sh_cast_skin && pr->role == ROLE_WORLD_SKIN && !pr->is_skinned);
    if (!is_caster) {
        g_st_sk_role++;
        if (pr->role == ROLE_ALPHA) g_st_rl_al++;
        else if (pr->role == ROLE_WORLD_SKIN) g_st_rl_sn++;
        else if (pr->role == ROLE_IGNORE) g_st_rl_ig++;
        else g_st_rl_un++;
        return;
    }
    if (!pr->has_mvp || !pr->is_persp) { g_st_sk_ortho++; return; }
    if (g_blend) {
        if (g_bl_logged < 6) {
            g_bl_logged++;
            GLint sr = 0, dr = 0;
            glGetIntegerv(GL_BLEND_SRC_RGB, &sr);
            glGetIntegerv(GL_BLEND_DST_RGB, &dr);
            int real_bl = glIsEnabled(GL_BLEND) ? 1 : 0;
            char bmsg[160];
            snprintf(bmsg, sizeof(bmsg), "bl-draw#%d real=%d src=0x%x dst=0x%x cnt=%d vbo=%u",
                     g_bl_logged, real_bl, (unsigned)sr, (unsigned)dr, (int)count, g_cur_vbo);
            glog(bmsg);
        }
        if (g_sh_skip_blend) { g_st_sk_blend++; return; }
        g_st_bl_pass++;
    }
    if (pr->loc_pos < 0 || pr->loc_pos >= MAX_ATTR) { g_st_sk_pos++; return; }
    struct AttrState *a = &g_attr[pr->loc_pos];
    if (!a->enabled || a->vbo == 0 || a->size < 3) { g_st_sk_novbo++; return; }
    if (indexed && g_cur_ebo == 0) { g_st_sk_noebo++; return; }
    if (g_rec_cnt >= REC_CAP) { g_st_rec_drop++; return; }
    g_st_rec_ok++;

    struct DrawRec *r = &g_rec[g_rec_cnt++];
    r->valid = 1;
    r->indexed = indexed;
    r->mode = mode;
    r->count = count;
    r->type = type;
    r->first = first;
    r->indices = indices;
    r->vbo = a->vbo;
    r->ebo = indexed ? g_cur_ebo : 0;
    r->pos_size = a->size;
    r->pos_type = a->type;
    r->pos_norm = a->norm;
    r->pos_stride = a->stride;
    r->pos_ptr = a->ptr;
    r->role = pr->role;
    r->has_uv = 0; r->uv_vbo = 0; r->tex0 = 0;
    if (pr->role == ROLE_ALPHA) {
        ensure_prog_uv_info(pr);
        if (pr->loc_uv >= 0 && pr->loc_uv < MAX_ATTR) {
            struct AttrState *ua = &g_attr[pr->loc_uv];
            if (ua->enabled && ua->vbo != 0 && ua->size >= 2) {
                r->has_uv = 1; r->uv_vbo = ua->vbo;
                r->uv_size = 2; r->uv_type = ua->type;
                r->uv_norm = ua->norm; r->uv_stride = ua->stride; r->uv_ptr = ua->ptr;
            }
        }
        int du = (pr->diff_unit >= 0 && pr->diff_unit < 8) ? pr->diff_unit : 0;
        r->tex0 = g_bound_tex[du];
    }
    float camrel[16];
    build_camrel(pr->last_mvp, camrel);
    memcpy(r->camrel, camrel, sizeof(r->camrel));
    memcpy(r->mvp, pr->last_mvp, sizeof(r->mvp));
    r->has_mvp = 1;
    r->camrel_org[0] = camrel[12];
    r->camrel_org[1] = camrel[13];
    r->camrel_org[2] = camrel[14];
    if (pr->role == ROLE_WORLD) g_world_seen = 1;
    if (pr->loc_nmat >= 0) {
        float nmat_d[9];
        build_nmat_from_camrel(camrel, nmat_d);
        glUniformMatrix3fv(pr->loc_nmat, 1, GL_FALSE, nmat_d);
    }
    if (g_sh_dp_on && g_sh_obj_dp) {
        if (pr->role == ROLE_WORLD) {
            update_dp(count, first, indices, r->vbo, r->ebo, a->ptr, r->camrel_org);
        }
        float cam_dp[3] = {
            g_dp_locked ? g_sh_dp[0] : g_dp_vel[0],
            g_dp_locked ? g_sh_dp[1] : g_dp_vel[1],
            g_dp_locked ? g_sh_dp[2] : g_dp_vel[2]
        };
        if (gf_abs(cam_dp[0]) > 4.0f || gf_abs(cam_dp[1]) > 4.0f || gf_abs(cam_dp[2]) > 4.0f) {
            cam_dp[0] = cam_dp[1] = cam_dp[2] = 0.0f;
        }
        float org_d2 = r->camrel_org[0] * r->camrel_org[0] +
                       r->camrel_org[1] * r->camrel_org[1] +
                       r->camrel_org[2] * r->camrel_org[2];
        float dp_use[3] = { cam_dp[0], cam_dp[1], cam_dp[2] };
        float dr_n = 0.0f;
        int mc_n = 0;
        const struct PrevRec *qn = lookup_prev_rec_ex(
            g_prev, g_prev_bk, g_prev_ready,
            count, first, indices, r->vbo, r->ebo, a->ptr, r->role,
            r->camrel_org, camrel, cam_dp, 0, dp_use, &dr_n, &mc_n);
        if (!qn && mc_n > 1 && org_d2 < 1600.0f) {
            float zdp[3] = { 0.0f, 0.0f, 0.0f };
            float dr_z = 0.0f;
            int mc_z = 0;
            const struct PrevRec *qz = lookup_prev_rec_ex(
                g_prev, g_prev_bk, g_prev_ready,
                count, first, indices, r->vbo, r->ebo, a->ptr, r->role,
                r->camrel_org, camrel, zdp, 0, dp_use, &dr_z, &mc_z);
            if (qz) { qn = qz; dr_n = dr_z; mc_n = mc_z; }
        }
        float max_dr = (org_d2 < 3600.0f) ? 0.035f : 0.004f;
        int qn_ok = (qn && ((mc_n == 1 && dr_n <= max_dr) || (mc_n > 1 && dr_n <= 0.015f)));
        if (qn_ok) {
            g_st_odp_hit++;
            float dd = gf_sqrt(dp_use[0]*dp_use[0] + dp_use[1]*dp_use[1] + dp_use[2]*dp_use[2]);
            if (dd > g_st_odp_maxd) g_st_odp_maxd = dd;
            if (dr_n > g_st_odp_maxdr) g_st_odp_maxdr = dr_n;
            static int s_odp_bad_logs = 0;
            if (s_odp_bad_logs < 12 && g_dp_locked && g_frame_id >= 15u) {
                float ex = dp_use[0] - cam_dp[0], ey = dp_use[1] - cam_dp[1], ez = dp_use[2] - cam_dp[2];
                if (ex * ex + ey * ey + ez * ez > 0.25f) {
                    s_odp_bad_logs++;
                    char ob[220];
                    snprintf(ob, sizeof(ob), "odp-bad f=%u r=%d mc=%d v=%u cnt=%d dr=%.4f dp=(%.2f,%.2f,%.2f) cam=(%.2f,%.2f,%.2f) org=(%.1f,%.1f,%.1f)",
                             g_frame_id, r->role, mc_n, r->vbo, (int)count, dr_n,
                             dp_use[0], dp_use[1], dp_use[2], cam_dp[0], cam_dp[1], cam_dp[2],
                             r->camrel_org[0], r->camrel_org[1], r->camrel_org[2]);
                    glog(ob);
                }
            }
            if (pr->role == ROLE_WORLD && mc_n == 1 && dr_n < 0.002f && g_dp_smp_cnt < 64 &&
                gf_abs(dp_use[0]) < 16.0f && gf_abs(dp_use[1]) < 16.0f && gf_abs(dp_use[2]) < 16.0f) {
                g_dp_smp[g_dp_smp_cnt][0] = dp_use[0];
                g_dp_smp[g_dp_smp_cnt][1] = dp_use[1];
                g_dp_smp[g_dp_smp_cnt][2] = dp_use[2];
                g_dp_smp_cnt++;
            }
        } else {
            g_st_odp_miss++;
            dp_use[0] = cam_dp[0]; dp_use[1] = cam_dp[1]; dp_use[2] = cam_dp[2];
        }
        if (pr->loc_to_sh >= 0) {
            float cr_sh[16];
            if (gf_abs(dp_use[0]) > 16.0f || gf_abs(dp_use[1]) > 16.0f || gf_abs(dp_use[2]) > 16.0f) {
                dp_use[0] = dp_use[1] = dp_use[2] = 0.0f;
            }
            if (qn_ok && g_sh_exact_prev &&
                gf_abs(qn->camrel[12] - camrel[12]) < 16.0f &&
                gf_abs(qn->camrel[13] - camrel[13]) < 16.0f &&
                gf_abs(qn->camrel[14] - camrel[14]) < 16.0f) {
                memcpy(cr_sh, qn->camrel, sizeof(cr_sh));
            } else {
                memcpy(cr_sh, camrel, sizeof(cr_sh));
                cr_sh[12] += dp_use[0];
                cr_sh[13] += dp_use[1];
                cr_sh[14] += dp_use[2];
            }
            {
                const float *sh_c = g_sh_ren_valid ? g_sh_ren_center : g_sh_center;
                const float *sh_m = g_sh_ren_valid ? g_sh_ren_lmat : g_light_mat;
                cr_sh[12] -= sh_c[0];
                cr_sh[13] -= sh_c[1];
                cr_sh[14] -= sh_c[2];
                mat4_mul(pr->last_to_sh, sh_m, cr_sh);
            }
            C_ORIG(UniformMatrix4fv, pr->loc_to_sh, 1, GL_FALSE, pr->last_to_sh);
        }
        if (pr->loc_to_sh_far >= 0 && g_sh_far_on && g_sh_far_ready) {
            float dp_f[3] = { cam_dp[0], cam_dp[1], cam_dp[2] };
            float dr_f = 0.0f;
            int mc_f = 0;
            const struct PrevRec *qf = lookup_prev_rec_ex(
                g_prev_far, g_prev_far_bk, g_prev_far_ready,
                count, first, indices, r->vbo, r->ebo, a->ptr, r->role,
                r->camrel_org, camrel, NULL, 1, dp_f, &dr_f, &mc_f);
            int qf_ok = (qf && mc_f == 1 && dr_f <= 0.004f);
            if (qf_ok) {
                g_st_odp_fhit++;
            } else {
                g_st_odp_fmiss++;
                dp_f[0] = cam_dp[0]; dp_f[1] = cam_dp[1]; dp_f[2] = cam_dp[2];
            }
            float cr_f[16], ts_f[16];
            if (gf_abs(dp_f[0]) > 16.0f || gf_abs(dp_f[1]) > 16.0f || gf_abs(dp_f[2]) > 16.0f) {
                dp_f[0] = dp_f[1] = dp_f[2] = 0.0f;
            }
            if (qf_ok && g_sh_exact_prev &&
                gf_abs(qf->camrel[12] - camrel[12]) < 16.0f &&
                gf_abs(qf->camrel[13] - camrel[13]) < 16.0f &&
                gf_abs(qf->camrel[14] - camrel[14]) < 16.0f) {
                memcpy(cr_f, qf->camrel, sizeof(cr_f));
            } else {
                memcpy(cr_f, camrel, sizeof(cr_f));
                cr_f[12] += dp_f[0];
                cr_f[13] += dp_f[1];
                cr_f[14] += dp_f[2];
            }
            cr_f[12] -= g_sh_far_ren_center[0];
            cr_f[13] -= g_sh_far_ren_center[1];
            cr_f[14] -= g_sh_far_ren_center[2];
            mat4_mul(ts_f, g_sh_far_ren_lmat, cr_f);
            C_ORIG(UniformMatrix4fv, pr->loc_to_sh_far, 1, GL_FALSE, ts_f);
        }
    } else if (pr->role == ROLE_WORLD) {
        int dp_chg = update_dp(count, first, indices, r->vbo, r->ebo, a->ptr, r->camrel_org);
        if (g_sh_dp_on && dp_chg && pr->loc_to_sh >= 0) {
            float cr_sh[16];
            memcpy(cr_sh, camrel, sizeof(cr_sh));
            {
                const float *sh_c = g_sh_ren_valid ? g_sh_ren_center : g_sh_center;
                const float *sh_m = g_sh_ren_valid ? g_sh_ren_lmat : g_light_mat;
                {
                    float dpx = g_sh_dp[0] < -16.0f ? -16.0f : (g_sh_dp[0] > 16.0f ? 16.0f : g_sh_dp[0]);
                    float dpy = g_sh_dp[1] < -16.0f ? -16.0f : (g_sh_dp[1] > 16.0f ? 16.0f : g_sh_dp[1]);
                    float dpz = g_sh_dp[2] < -16.0f ? -16.0f : (g_sh_dp[2] > 16.0f ? 16.0f : g_sh_dp[2]);
                    cr_sh[12] += dpx - sh_c[0];
                    cr_sh[13] += dpy - sh_c[1];
                    cr_sh[14] += dpz - sh_c[2];
                }
                mat4_mul(pr->last_to_sh, sh_m, cr_sh);
            }
            C_ORIG(UniformMatrix4fv, pr->loc_to_sh, 1, GL_FALSE, pr->last_to_sh);
        }
        if (g_sh_dp_on && dp_chg && pr->loc_to_sh_far >= 0 && g_sh_far_on && g_sh_far_ready) {
            float cr_f[16], ts_f[16];
            memcpy(cr_f, camrel, sizeof(cr_f));
            float dpx = g_sh_dp[0] < -16.0f ? -16.0f : (g_sh_dp[0] > 16.0f ? 16.0f : g_sh_dp[0]);
            float dpy = g_sh_dp[1] < -16.0f ? -16.0f : (g_sh_dp[1] > 16.0f ? 16.0f : g_sh_dp[1]);
            float dpz = g_sh_dp[2] < -16.0f ? -16.0f : (g_sh_dp[2] > 16.0f ? 16.0f : g_sh_dp[2]);
            cr_f[12] += dpx - g_sh_far_ren_center[0];
            cr_f[13] += dpy - g_sh_far_ren_center[1];
            cr_f[14] += dpz - g_sh_far_ren_center[2];
            mat4_mul(ts_f, g_sh_far_ren_lmat, cr_f);
            C_ORIG(UniformMatrix4fv, pr->loc_to_sh_far, 1, GL_FALSE, ts_f);
        }
    }
}

#define TSWAY_CAP     2560
#define TSWAY_BK      512
#define TSWAY_SMP     95
#define TSWAY_MAX_GRP 16

struct TObjRec {
    GLuint vbo;
    unsigned long idx;
    GLsizei count;
    int role;
    float org[3];
    float last_dx[3];
    int has_dx;
    float ema_vel[3];
    float ema_spd;
    float last_rv[3];
    float last_rv_spd;
    int conf;
    int used;
};

struct TGrpRec {
    float P[3];
    float ema_vel[3];
    float ema_spd;
    float d_hat[2];
    float ph;
    float roll;
    float bob_z;
    int conf;
    int seed_cnt;
    GLuint seed_vbo;
    int used;
};

static struct TObjRec g_tobj[2][TSWAY_CAP];
static int g_tobj_cnt[2] = { 0, 0 };
static int g_tobj_cur = 0;
static int g_tobj_head[TSWAY_BK];
static int g_tobj_next[TSWAY_CAP];

static struct TGrpRec g_tgrp[TSWAY_MAX_GRP];
static int g_tgrp_cnt = 0;
static struct TGrpRec g_tgrp_prev[TSWAY_MAX_GRP];
static int g_tgrp_prev_cnt = 0;

static uint32_t g_tsway_frame = 0xFFFFFFFFu;
static float g_ts_smp[TSWAY_SMP][3];
static int g_ts_smp_cnt = 0;
static float g_ts_far_smp[TSWAY_SMP][3];
static int g_ts_far_cnt = 0;
static float g_ts_cam_d[3] = { 0.0f, 0.0f, 0.0f };
static int g_ts_cam_ok = 0;

static GLint g_ts_saved_loc = -1;
static float g_ts_saved_mvp[16];
static int g_ts_grp_logs = 0;
static int g_ts_child_logs = 0;
static uint32_t g_ts_last_grp_f = 0;
static uint32_t g_ts_last_child_f = 0;

static float ts_med(float a[], int n) {
    for (int i = 1; i < n; i++) {
        float v = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; }
        a[j + 1] = v;
    }
    return a[n / 2];
}

static unsigned int ts_hash(GLuint vbo, GLsizei count, unsigned long idx) {
    unsigned int h = (unsigned int)vbo * 2654435761u;
    h ^= (unsigned int)count * 40503u;
    h ^= (unsigned int)(idx >> 2);
    return h & (TSWAY_BK - 1);
}

static int ts_inv3(const float c0[3], const float c1[3], const float c2[3], float inv[9]) {
    float l0 = gf_sqrt(c0[0] * c0[0] + c0[1] * c0[1] + c0[2] * c0[2]);
    float l1 = gf_sqrt(c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2]);
    float l2 = gf_sqrt(c2[0] * c2[0] + c2[1] * c2[1] + c2[2] * c2[2]);
    if (l0 < 1e-4f || l1 < 1e-4f || l2 < 1e-4f) return 0;
    float a00 = c0[0], a01 = c1[0], a02 = c2[0];
    float a10 = c0[1], a11 = c1[1], a12 = c2[1];
    float a20 = c0[2], a21 = c1[2], a22 = c2[2];
    float d0 = a11 * a22 - a12 * a21;
    float d1 = a12 * a20 - a10 * a22;
    float d2 = a10 * a21 - a11 * a20;
    float det = a00 * d0 + a01 * d1 + a02 * d2;
    if (gf_abs(det) < 0.05f * l0 * l1 * l2) return 0;
    float id = 1.0f / det;
    inv[0] = d0 * id;
    inv[1] = (a02 * a21 - a01 * a22) * id;
    inv[2] = (a01 * a12 - a02 * a11) * id;
    inv[3] = d1 * id;
    inv[4] = (a00 * a22 - a02 * a20) * id;
    inv[5] = (a02 * a10 - a00 * a12) * id;
    inv[6] = d2 * id;
    inv[7] = (a01 * a20 - a00 * a21) * id;
    inv[8] = (a00 * a11 - a01 * a10) * id;
    return 1;
}

static void tsway_build_groups(int prev, int np) {
    for (int k = 0; k < g_tgrp_cnt; k++) g_tgrp_prev[k] = g_tgrp[k];
    g_tgrp_prev_cnt = g_tgrp_cnt;
    for (int k = 0; k < g_tgrp_prev_cnt; k++) g_tgrp_prev[k].used = 0;
    g_tgrp_cnt = 0;
    if (!g_ts_cam_ok || np <= 0) return;
    if (np > TSWAY_CAP) np = TSWAY_CAP;

    int picked[TSWAY_CAP];
    memset(picked, 0, (size_t)np * sizeof(int));

    for (int pass = 0; pass < TSWAY_MAX_GRP; pass++) {
        int best_i = -1;
        int best_cnt = 0;
        for (int i = 0; i < np; i++) {
            if (picked[i]) continue;
            struct TObjRec *o = &g_tobj[prev][i];
            if (o->vbo == 0 || o->count < g_tsway_min_cnt) continue;
            if (o->role == ROLE_IGNORE || o->role == ROLE_SKY) continue;
            if (o->conf < 6 || o->last_rv_spd <= 0.030f) continue;
            if (o->ema_spd < 0.035f || o->ema_spd > 3.5f) continue;
            float d2 = o->org[0] * o->org[0] + o->org[1] * o->org[1] + o->org[2] * o->org[2];
            if (d2 > 25600.0f) continue;
            if (o->count > best_cnt) {
                best_cnt = o->count;
                best_i = i;
            }
        }
        if (best_i < 0) break;
        picked[best_i] = 1;
        struct TObjRec *sd = &g_tobj[prev][best_i];

        float px = sd->org[0] + g_ts_cam_d[0] + sd->ema_vel[0];
        float py = sd->org[1] + g_ts_cam_d[1] + sd->ema_vel[1];
        float pz = sd->org[2] + g_ts_cam_d[2] + sd->ema_vel[2];

        int merged = 0;
        for (int k = 0; k < g_tgrp_cnt; k++) {
            struct TGrpRec *g = &g_tgrp[k];
            float ex = px - g->P[0], ey = py - g->P[1], ez = pz - g->P[2];
            if (ex * ex + ey * ey < 81.0f && gf_abs(ez) < 4.5f) {
                float dvx = sd->ema_vel[0] - g->ema_vel[0];
                float dvy = sd->ema_vel[1] - g->ema_vel[1];
                float dvz = sd->ema_vel[2] - g->ema_vel[2];
                float tol = 0.06f + 0.30f * g->ema_spd;
                if (dvx * dvx + dvy * dvy + dvz * dvz < tol * tol) {
                    merged = 1;
                    break;
                }
            }
        }
        if (merged) continue;

        struct TGrpRec *g = &g_tgrp[g_tgrp_cnt++];
        g->P[0] = px; g->P[1] = py; g->P[2] = pz;
        g->ema_vel[0] = sd->ema_vel[0];
        g->ema_vel[1] = sd->ema_vel[1];
        g->ema_vel[2] = sd->ema_vel[2];
        g->ema_spd = sd->ema_spd;
        g->conf = sd->conf;
        g->seed_cnt = sd->count;
        g->seed_vbo = sd->vbo;
        g->used = 0;

        float hlen = gf_sqrt(g->ema_vel[0] * g->ema_vel[0] + g->ema_vel[1] * g->ema_vel[1]);
        float cur_dx = (hlen > 0.02f) ? (g->ema_vel[0] / hlen) : 1.0f;
        float cur_dy = (hlen > 0.02f) ? (g->ema_vel[1] / hlen) : 0.0f;

        int match_p = -1;
        float best_pd2 = 16.0f;
        for (int k = 0; k < g_tgrp_prev_cnt; k++) {
            struct TGrpRec *pg = &g_tgrp_prev[k];
            if (pg->used) continue;
            float ppx = pg->P[0] + g_ts_cam_d[0] + pg->ema_vel[0];
            float ppy = pg->P[1] + g_ts_cam_d[1] + pg->ema_vel[1];
            float ppz = pg->P[2] + g_ts_cam_d[2] + pg->ema_vel[2];
            float ex = px - ppx, ey = py - ppy, ez = pz - ppz;
            float e2 = ex * ex + ey * ey + ez * ez;
            if (e2 < best_pd2) { best_pd2 = e2; match_p = k; }
        }

        if (match_p >= 0) {
            struct TGrpRec *pg = &g_tgrp_prev[match_p];
            pg->used = 1;
            g->ph = pg->ph;
            if (hlen > 0.02f) {
                if (cur_dx * pg->d_hat[0] + cur_dy * pg->d_hat[1] < 0.0f) {
                    cur_dx = -cur_dx;
                    cur_dy = -cur_dy;
                }
                float bx = pg->d_hat[0] * 0.85f + cur_dx * 0.15f;
                float by = pg->d_hat[1] * 0.85f + cur_dy * 0.15f;
                float bl = gf_sqrt(bx * bx + by * by);
                if (bl > 1e-4f) { g->d_hat[0] = bx / bl; g->d_hat[1] = by / bl; }
                else { g->d_hat[0] = pg->d_hat[0]; g->d_hat[1] = pg->d_hat[1]; }
            } else {
                g->d_hat[0] = pg->d_hat[0];
                g->d_hat[1] = pg->d_hat[1];
            }
        } else {
            unsigned int phh = ((unsigned int)sd->vbo * 2654435761u) ^ (unsigned int)sd->count;
            g->ph = (float)(phh & 1023u) * (6.2831853f / 1024.0f);
            g->d_hat[0] = cur_dx;
            g->d_hat[1] = cur_dy;
        }

        float spd_t = gf_clamp((g->ema_spd - 0.025f) / 0.30f, 0.0f, 1.0f);
        float conf_t = gf_clamp((float)(g->conf - 5) / 6.0f, 0.0f, 1.0f);
        float w = spd_t * conf_t * gf_clamp(g_tsway_amp, 0.0f, 2.5f);
        float t = get_time_sec() * g_tsway_speed;
        float ph = g->ph;
        g->roll = gf_clamp((0.0055f * gf_sin(t * 1.95f + ph) + 0.0028f * gf_sin(t * 3.85f + ph * 1.7f)) * w,
                           -0.026f, 0.026f);
        g->bob_z = (0.0065f * gf_sin(t * 5.20f + ph * 1.3f) + 0.0030f * gf_sin(t * 10.70f + ph * 2.1f)) * w;
    }

    if (g_tgrp_cnt > 0 && g_ts_grp_logs < 12 && (g_frame_id - g_ts_last_grp_f) >= 25) {
        g_ts_grp_logs++;
        g_ts_last_grp_f = g_frame_id;
        struct TGrpRec *g = &g_tgrp[0];
        char gmsg[240];
        snprintf(gmsg, sizeof(gmsg),
                 "tsway-grp n=%d P=(%.1f,%.1f,%.1f) cnt=%d vbo=%u v=%.3f d=(%.2f,%.2f) roll=%.2fdeg bob=%.3f",
                 g_tgrp_cnt, g->P[0], g->P[1], g->P[2], g->seed_cnt, g->seed_vbo,
                 g->ema_spd, g->d_hat[0], g->d_hat[1], g->roll * 57.2958f, g->bob_z);
        glog(gmsg);
    }
}

static void tsway_begin_frame(void) {
    int prev = g_tobj_cur;
    int np = g_tobj_cnt[prev];
    int use_far = (g_ts_far_cnt >= 5);
    int n = use_far ? g_ts_far_cnt : g_ts_smp_cnt;
    if (n >= 5) {
        float ax[TSWAY_SMP], ay[TSWAY_SMP], az[TSWAY_SMP];
        for (int i = 0; i < n; i++) {
            ax[i] = use_far ? g_ts_far_smp[i][0] : g_ts_smp[i][0];
            ay[i] = use_far ? g_ts_far_smp[i][1] : g_ts_smp[i][1];
            az[i] = use_far ? g_ts_far_smp[i][2] : g_ts_smp[i][2];
        }
        float mx = ts_med(ax, n);
        float my = ts_med(ay, n);
        float mz = ts_med(az, n);
        if (mx * mx + my * my + mz * mz < 16.0f) {
            g_ts_cam_d[0] = mx; g_ts_cam_d[1] = my; g_ts_cam_d[2] = mz;
            g_ts_cam_ok = 1;
        } else {
            g_ts_cam_d[0] = g_ts_cam_d[1] = g_ts_cam_d[2] = 0.0f;
            g_ts_cam_ok = 0;
        }
    } else {
        g_ts_cam_d[0] = g_ts_cam_d[1] = g_ts_cam_d[2] = 0.0f;
        g_ts_cam_ok = 0;
    }

    /* Zero-lag evaluation: last_dx and g_ts_cam_d are from the exact same frame */
    for (int i = 0; i < np; i++) {
        struct TObjRec *o = &g_tobj[prev][i];
        if (!g_ts_cam_ok || !o->has_dx) {
            o->ema_vel[0] = o->ema_vel[1] = o->ema_vel[2] = 0.0f;
            o->ema_spd = 0.0f;
            o->last_rv[0] = o->last_rv[1] = o->last_rv[2] = 0.0f;
            o->last_rv_spd = 0.0f;
            o->conf = 0;
            continue;
        }
        float rx = o->last_dx[0] - g_ts_cam_d[0];
        float ry = o->last_dx[1] - g_ts_cam_d[1];
        float rz = o->last_dx[2] - g_ts_cam_d[2];
        float rv = gf_sqrt(rx * rx + ry * ry + rz * rz);
        o->last_rv[0] = rx; o->last_rv[1] = ry; o->last_rv[2] = rz;
        o->last_rv_spd = rv;

        if (rv > 0.030f && rv < 3.5f) {
            if (o->conf >= 2 && o->ema_spd > 0.030f) {
                float dot = (rx * o->ema_vel[0] + ry * o->ema_vel[1] + rz * o->ema_vel[2]) / (rv * o->ema_spd);
                if (dot < 0.25f) {
                    o->conf = 1;
                    o->ema_vel[0] = rx; o->ema_vel[1] = ry; o->ema_vel[2] = rz;
                } else {
                    o->conf = (o->conf + 2 > 14) ? 14 : (o->conf + 2);
                    o->ema_vel[0] = o->ema_vel[0] * 0.70f + rx * 0.30f;
                    o->ema_vel[1] = o->ema_vel[1] * 0.70f + ry * 0.30f;
                    o->ema_vel[2] = o->ema_vel[2] * 0.70f + rz * 0.30f;
                }
            } else {
                o->conf = (o->conf + 2 > 14) ? 14 : (o->conf + 2);
                o->ema_vel[0] = rx; o->ema_vel[1] = ry; o->ema_vel[2] = rz;
            }
            o->ema_spd = gf_sqrt(o->ema_vel[0] * o->ema_vel[0] +
                                 o->ema_vel[1] * o->ema_vel[1] +
                                 o->ema_vel[2] * o->ema_vel[2]);
        } else {
            o->conf = (rv <= 0.020f) ? 0 : ((o->conf >= 3) ? (o->conf - 3) : 0);
            o->ema_vel[0] *= 0.40f;
            o->ema_vel[1] *= 0.40f;
            o->ema_vel[2] *= 0.40f;
            o->ema_spd = gf_sqrt(o->ema_vel[0] * o->ema_vel[0] +
                                 o->ema_vel[1] * o->ema_vel[1] +
                                 o->ema_vel[2] * o->ema_vel[2]);
        }
    }

    tsway_build_groups(prev, np);

    for (int i = 0; i < TSWAY_BK; i++) g_tobj_head[i] = -1;
    for (int i = 0; i < np; i++) {
        g_tobj[prev][i].used = 0;
        unsigned int h = ts_hash(g_tobj[prev][i].vbo, g_tobj[prev][i].count, g_tobj[prev][i].idx);
        g_tobj_next[i] = g_tobj_head[h];
        g_tobj_head[h] = i;
    }

    g_tobj_cur = 1 - prev;
    g_tobj_cnt[g_tobj_cur] = 0;
    g_ts_smp_cnt = 0;
    g_ts_far_cnt = 0;
    g_tsway_frame = g_frame_id;
}

struct TsRejKey { GLuint prog, vbo; GLsizei count; int role, why; };
static struct TsRejKey g_ts_rej_seen[96];
static int g_ts_rej_cnt = 0;
static int g_ts_rej_q[8][2] = { {0} };
static int g_ts_child_r_cnt[6] = { 0 };
static void ts_log_rej(GLuint prog, int role, GLsizei count, GLuint vbo, int why,
                       float gd, float ez, int cf, float rv, float es, float dot) {
    if (g_ts_rej_cnt >= 96 || g_frame_id < 40u || why < 1 || why >= 8) return;
    int fast = 0;
    for (int k = 0; k < g_tgrp_cnt; k++) {
        if (g_tgrp[k].ema_spd >= 0.12f) { fast = 1; break; }
    }
    if (!fast) return;
    int rg = (role == ROLE_WORLD) ? 0 : 1;
    int lim = (rg == 0) ? 6 : 10;
    if (g_ts_rej_q[why][rg] >= lim) return;
    for (int i = 0; i < g_ts_rej_cnt; i++) {
        if (g_ts_rej_seen[i].prog == prog && g_ts_rej_seen[i].vbo == vbo &&
            g_ts_rej_seen[i].count == count && g_ts_rej_seen[i].role == role &&
            g_ts_rej_seen[i].why == why) return;
    }
    g_ts_rej_seen[g_ts_rej_cnt].prog = prog;
    g_ts_rej_seen[g_ts_rej_cnt].vbo = vbo;
    g_ts_rej_seen[g_ts_rej_cnt].count = count;
    g_ts_rej_seen[g_ts_rej_cnt].role = role;
    g_ts_rej_seen[g_ts_rej_cnt].why = why;
    g_ts_rej_cnt++;
    g_ts_rej_q[why][rg]++;
    char msg[240];
    snprintf(msg, sizeof(msg),
             "tsway-rej why=%d p=%u r=%d cnt=%d vbo=%u gd=%.1f ez=%.1f cf=%d rv=%.3f es=%.3f dot=%.2f",
             why, prog, role, (int)count, vbo, gd, ez, cf, rv, es, dot);
    glog(msg);
}
static int ts_near_grp(const float org[3], float *out_gd, float *out_ez) {
    if (g_tgrp_cnt <= 0) return 0;
    float best2 = 1e9f, bez = 99.0f;
    for (int k = 0; k < g_tgrp_cnt; k++) {
        float ex = org[0] - g_tgrp[k].P[0];
        float ey = org[1] - g_tgrp[k].P[1];
        float ez = org[2] - g_tgrp[k].P[2];
        float d2 = ex * ex + ey * ey;
        if (d2 < best2) { best2 = d2; bez = ez; }
    }
    if (out_gd) *out_gd = gf_sqrt(best2);
    if (out_ez) *out_ez = bez;
    return (best2 <= 256.0f && gf_abs(bez) <= 7.0f);
}

static int tsway_apply_before_draw(GLenum mode, GLsizei count, unsigned long idx_k) {
    if (!g_tsway_on || !g_cfg_enabled || g_in_sh_pass || !g_cam_valid || !g_cur_prog) return 0;
    if (g_tsway_amp <= 0.001f || count < 3) return 0;
    if (mode != GL_TRIANGLES && mode != GL_TRIANGLE_STRIP) return 0;
    if (g_vp_w < 400 || g_vp_h < 240 || (g_max_vp_w >= 400 && g_vp_w * 2 < g_max_vp_w)) return 0;
    struct ProgRec *pr = prog_slot(g_cur_prog);
    if (!pr) return 0;
    GLuint vbo = (pr->loc_pos >= 0 && pr->loc_pos < MAX_ATTR) ? g_attr[pr->loc_pos].vbo : 0;
    if (pr->role == ROLE_SKY) return 0;
    if (pr->role == ROLE_IGNORE) {
        if (pr->is_persp && pr->has_mvp && g_tgrp_cnt > 0 && count >= 6)
            ts_log_rej(pr->prog, pr->role, count, vbo, 1, -1.0f, 0.0f, 0, 0.0f, 0.0f, -2.0f);
        return 0;
    }
    if (!pr->has_mvp || !pr->is_persp || pr->loc_mvp < 0) {
        if (g_tgrp_cnt > 0 && count >= 6)
            ts_log_rej(pr->prog, pr->role, count, vbo, 2, -1.0f, 0.0f, 0, 0.0f, 0.0f, -2.0f);
        return 0;
    }
    if (gf_abs(g_cam.fx) < 1e-4f || gf_abs(g_cam.fy) < 1e-4f) return 0;

    if (g_tsway_frame != g_frame_id) tsway_begin_frame();
    int cur = g_tobj_cur;
    int prev = 1 - cur;
    if (g_tobj_cnt[cur] >= TSWAY_CAP) return 0;

    float camrel[16];
    build_camrel(pr->last_mvp, camrel);
    float org[3] = { camrel[12], camrel[13], camrel[14] };
    float dist2 = org[0] * org[0] + org[1] * org[1] + org[2] * org[2];
    if (dist2 > 1e8f) return 0;
    float dist = gf_sqrt(dist2);

    unsigned int h = ts_hash(vbo, count, idx_k);
    int best_i = -1;
    float best_d2 = 9.0f;
    for (int i = g_tobj_head[h]; i >= 0; i = g_tobj_next[i]) {
        struct TObjRec *pv = &g_tobj[prev][i];
        if (pv->used || pv->vbo != vbo || pv->count != count || pv->idx != idx_k || pv->role != pr->role) continue;
        float px = pv->org[0] + (g_ts_cam_ok ? g_ts_cam_d[0] : 0.0f) + pv->ema_vel[0];
        float py = pv->org[1] + (g_ts_cam_ok ? g_ts_cam_d[1] : 0.0f) + pv->ema_vel[1];
        float pz = pv->org[2] + (g_ts_cam_ok ? g_ts_cam_d[2] : 0.0f) + pv->ema_vel[2];
        float ex = org[0] - px, ey = org[1] - py, ez = org[2] - pz;
        float e2 = ex * ex + ey * ey + ez * ez;
        if (e2 < best_d2) { best_d2 = e2; best_i = i; }
    }

    int slot = g_tobj_cnt[cur]++;
    struct TObjRec *rec = &g_tobj[cur][slot];
    rec->vbo = vbo;
    rec->idx = idx_k;
    rec->count = count;
    rec->role = pr->role;
    rec->org[0] = org[0]; rec->org[1] = org[1]; rec->org[2] = org[2];
    rec->used = 0;

    if (best_i < 0) {
        rec->has_dx = 0;
        rec->last_dx[0] = rec->last_dx[1] = rec->last_dx[2] = 0.0f;
        rec->ema_vel[0] = rec->ema_vel[1] = rec->ema_vel[2] = 0.0f;
        rec->ema_spd = 0.0f;
        rec->last_rv[0] = rec->last_rv[1] = rec->last_rv[2] = 0.0f;
        rec->last_rv_spd = 0.0f;
        rec->conf = 0;
        if (count >= 6) {
            float _gd = 0.0f, _ez = 0.0f;
            if (ts_near_grp(org, &_gd, &_ez))
                ts_log_rej(pr->prog, pr->role, count, vbo, 3, _gd, _ez, 0, 0.0f, 0.0f, -2.0f);
        }
        return 0;
    }

    struct TObjRec *pv = &g_tobj[prev][best_i];
    pv->used = 1;
    float dx = org[0] - pv->org[0];
    float dy = org[1] - pv->org[1];
    float dz = org[2] - pv->org[2];
    rec->last_dx[0] = dx; rec->last_dx[1] = dy; rec->last_dx[2] = dz;
    rec->has_dx = 1;
    /* Carry over zero-lag velocity from prev frame */
    rec->ema_vel[0] = pv->ema_vel[0]; rec->ema_vel[1] = pv->ema_vel[1]; rec->ema_vel[2] = pv->ema_vel[2];
    rec->ema_spd = pv->ema_spd;
    rec->last_rv[0] = pv->last_rv[0]; rec->last_rv[1] = pv->last_rv[1]; rec->last_rv[2] = pv->last_rv[2];
    rec->last_rv_spd = pv->last_rv_spd;
    rec->conf = pv->conf;

    if (count >= g_tsway_min_cnt && pr->role == ROLE_WORLD && g_ts_smp_cnt < TSWAY_SMP) {
        g_ts_smp[g_ts_smp_cnt][0] = dx;
        g_ts_smp[g_ts_smp_cnt][1] = dy;
        g_ts_smp[g_ts_smp_cnt][2] = dz;
        g_ts_smp_cnt++;
    }
    if (dist > 30.0f && count >= g_tsway_min_cnt && pr->role == ROLE_WORLD && g_ts_far_cnt < TSWAY_SMP) {
        g_ts_far_smp[g_ts_far_cnt][0] = dx;
        g_ts_far_smp[g_ts_far_cnt][1] = dy;
        g_ts_far_smp[g_ts_far_cnt][2] = dz;
        g_ts_far_cnt++;
    }

    if (!g_ts_cam_ok || g_tgrp_cnt <= 0 || dist > 165.0f) return 0;
    if (rec->conf < 4 || rec->last_rv_spd <= 0.030f || rec->ema_spd <= 0.030f) {
        if (count >= 6) {
            float _gd = 0.0f, _ez = 0.0f;
            if (ts_near_grp(org, &_gd, &_ez))
                ts_log_rej(pr->prog, pr->role, count, vbo, (rec->conf < 4) ? 4 : 5,
                           _gd, _ez, rec->conf, rec->last_rv_spd, rec->ema_spd, -2.0f);
        }
        return 0;
    }

    int best_g = -1;
    float best_gd2 = 256.0f; /* v2.32: synced with ts_near_grp 16.0m */
    float best_dot = 0.0f;
    float rej_dot = -2.0f;
    for (int k = 0; k < g_tgrp_cnt; k++) {
        struct TGrpRec *g = &g_tgrp[k];
        float ex = org[0] - g->P[0];
        float ey = org[1] - g->P[1];
        float ez = org[2] - g->P[2];
        float gd2 = ex * ex + ey * ey;
        if (gd2 >= best_gd2 || gf_abs(ez) > 7.0f) continue; /* v2.32: synced with ts_near_grp */
        float rv_dot = (rec->last_rv[0] * g->ema_vel[0] +
                        rec->last_rv[1] * g->ema_vel[1] +
                        rec->last_rv[2] * g->ema_vel[2]) / (rec->last_rv_spd * g->ema_spd);
        if (rv_dot > rej_dot) rej_dot = rv_dot;
        float ev_dot = (rec->ema_vel[0] * g->ema_vel[0] +
                        rec->ema_vel[1] * g->ema_vel[1] +
                        rec->ema_vel[2] * g->ema_vel[2]) / (rec->ema_spd * g->ema_spd);
        float spd_diff = gf_abs(rec->ema_spd - g->ema_spd);
        float rv_spd_diff = gf_abs(rec->last_rv_spd - g->ema_spd);
        float spd_lim = 0.08f + 0.45f * g->ema_spd;
        if (spd_diff > spd_lim && rv_spd_diff > spd_lim) continue;
        float min_rv_dot = (rec->conf >= 8) ? 0.60f : 0.72f;
        if (rv_dot < min_rv_dot) continue;
        if (ev_dot < 0.75f) continue;
        float dvx = rec->ema_vel[0] - g->ema_vel[0];
        float dvy = rec->ema_vel[1] - g->ema_vel[1];
        float dvz = rec->ema_vel[2] - g->ema_vel[2];
        float rvx = rec->last_rv[0] - g->ema_vel[0];
        float rvy = rec->last_rv[1] - g->ema_vel[1];
        float rvz = rec->last_rv[2] - g->ema_vel[2];
        float tol = 0.09f + 0.45f * g->ema_spd;
        float tol_rv = 0.10f + 0.48f * g->ema_spd;
        int ok_ema = (dvx * dvx + dvy * dvy + dvz * dvz <= tol * tol);
        int ok_rv = (rv_dot >= 0.80f && (rvx * rvx + rvy * rvy + rvz * rvz <= tol_rv * tol_rv));
        if (ok_ema || ok_rv) {
            best_gd2 = gd2;
            best_dot = rv_dot;
            best_g = k;
        }
    }
    if (best_g < 0) {
        if (count >= 6) {
            float _gd = 0.0f, _ez = 0.0f;
            if (ts_near_grp(org, &_gd, &_ez))
                ts_log_rej(pr->prog, pr->role, count, vbo, 6,
                           _gd, _ez, rec->conf, rec->last_rv_spd, rec->ema_spd, rej_dot);
        }
        return 0;
    }

    struct TGrpRec *g = &g_tgrp[best_g];
    if (gf_abs(g->roll) < 1e-5f && gf_abs(g->bob_z) < 1e-5f) return 0;

    float c0[3] = { camrel[0], camrel[1], camrel[2] };
    float c1[3] = { camrel[4], camrel[5], camrel[6] };
    float c2[3] = { camrel[8], camrel[9], camrel[10] };
    float inv[9];
    if (!ts_inv3(c0, c1, c2, inv)) return 0;

    float ux = g->d_hat[0], uy = g->d_hat[1];
    float cs = gf_cos(g->roll), sn = gf_sin(g->roll), kc = 1.0f - cs;
    float R[9] = {
        cs + kc * ux * ux,  kc * ux * uy,       sn * uy,
        kc * ux * uy,       cs + kc * uy * uy, -sn * ux,
       -sn * uy,            sn * ux,            cs
    };

    float ra[3][3];
    for (int col = 0; col < 3; col++) {
        const float *u = (col == 0) ? c0 : ((col == 1) ? c1 : c2);
        ra[col][0] = R[0] * u[0] + R[1] * u[1] + R[2] * u[2];
        ra[col][1] = R[3] * u[0] + R[4] * u[1] + R[5] * u[2];
        ra[col][2] = R[6] * u[0] + R[7] * u[1] + R[8] * u[2];
    }

    float S[16];
    for (int col = 0; col < 3; col++) {
        for (int row = 0; row < 3; row++) {
            S[col * 4 + row] = inv[row * 3 + 0] * ra[col][0]
                             + inv[row * 3 + 1] * ra[col][1]
                             + inv[row * 3 + 2] * ra[col][2];
        }
        S[col * 4 + 3] = 0.0f;
    }

    float dv[3] = { org[0] - g->P[0], org[1] - g->P[1], org[2] - g->P[2] };
    float tv[3] = {
        (R[0] * dv[0] + R[1] * dv[1] + R[2] * dv[2]) - dv[0],
        (R[3] * dv[0] + R[4] * dv[1] + R[5] * dv[2]) - dv[1],
        (R[6] * dv[0] + R[7] * dv[1] + R[8] * dv[2]) - dv[2] + g->bob_z
    };
    S[12] = inv[0] * tv[0] + inv[1] * tv[1] + inv[2] * tv[2];
    S[13] = inv[3] * tv[0] + inv[4] * tv[1] + inv[5] * tv[2];
    S[14] = inv[6] * tv[0] + inv[7] * tv[1] + inv[8] * tv[2];
    S[15] = 1.0f;

    float smvp[16];
    mat4_mul(smvp, pr->last_mvp, S);
    g_ts_saved_loc = pr->loc_mvp;
    memcpy(g_ts_saved_mvp, pr->last_mvp, sizeof(g_ts_saved_mvp));
    C_ORIG(UniformMatrix4fv, pr->loc_mvp, 1, GL_FALSE, smvp);

    int r_idx = (pr->role >= 0 && pr->role < 6) ? pr->role : 0;
    if ((count < g_tsway_min_cnt || pr->role != ROLE_WORLD || vbo == 598u || vbo == 616u) &&
        g_ts_child_r_cnt[r_idx] < 12 && g_ts_child_logs < 40 && (g_frame_id - g_ts_last_child_f) >= 10) {
        g_ts_child_r_cnt[r_idx]++;
        g_ts_child_logs++;
        g_ts_last_child_f = g_frame_id;
        char cmsg[240];
        snprintf(cmsg, sizeof(cmsg),
                 "tsway-child p=%u r=%d cnt=%d vbo=%u d_grp=%.1f rv=%.3f dot=%.2f roll=%.2fdeg",
                 pr->prog, pr->role, (int)count, vbo, gf_sqrt(best_gd2),
                 rec->last_rv_spd, best_dot, g->roll * 57.2958f);
        glog(cmsg);
    }
    return 1;
}

static void tsway_restore_after_draw(void) {
    if (g_ts_saved_loc >= 0) {
        C_ORIG(UniformMatrix4fv, g_ts_saved_loc, 1, GL_FALSE, g_ts_saved_mvp);
        g_ts_saved_loc = -1;
    }
}

static void mb_try_before_hud(GLsizei count) {
    if (!g_cfg_enabled || g_in_sh_pass || !g_cur_prog) return;
    struct ProgRec *pr = prog_slot(g_cur_prog);
    if (!pr) return;
    if (pr->role == ROLE_WORLD && pr->is_persp) {
        ensure_vp();
        if (g_vp_w >= 400 && g_vp_h >= 240 && g_vp_w * 4 >= g_max_vp_w * 3 && g_vp_h * 4 >= g_max_vp_h * 3) {
            g_3d_world_draws++;
            if (g_last_3d_f != g_frame_id) {
                g_last_3d_f = g_frame_id;
                glGetIntegerv(GL_FRAMEBUFFER_BINDING, &g_last_3d_fbo);
                glGetIntegerv(GL_VIEWPORT, g_last_3d_vp);
            }
        }
        return;
    }
    if ((g_mb_str <= 0.005f && g_mb_speed <= 0.005f) || g_3d_world_draws < 12 || g_last_3d_f != g_frame_id || g_mb_last_f == g_frame_id) return;
    g_mb_dbg_r = pr->role;
    g_mb_dbg_p = pr->is_persp;
    g_mb_dbg_h = pr->has_mvp;
    g_mb_dbg_m = pr->loc_mvp;
    ensure_vp();
    if (g_vp_w < 400 || g_vp_h < 240) return;
    int why = 0;
    if (pr->has_mvp && !pr->is_persp) why = 1;
    else if (pr->loc_mvp < 0) why = 2;
    if (!why) return;
    g_mb_trig_why = why;
    g_mb_trig_r = pr->role;
    g_mb_trig_cnt = (int)count;
    if (!g_mb_seen_logged) {
        g_mb_seen_logged = 1;
        char hm[160];
        snprintf(hm, sizeof(hm), "mb-hooked f=%u why=%d r=%d p=%d h=%d m=%d 3dw=%d vp=%dx%d",
                 g_frame_id, why, pr->role, pr->is_persp, pr->has_mvp, pr->loc_mvp, g_3d_world_draws, g_vp_w, g_vp_h);
        glog(hm);
    }
    mb_apply_pass();
}

static void live_cam_sync_draw(int rec_idx) {
    if (rec_idx < 0 || rec_idx >= g_rec_cnt) return;
    struct DrawRec *r = &g_rec[rec_idx];
    if (!r->valid || r->role != ROLE_WORLD || !r->has_mvp || !is_persp_mat(r->mvp)) return;
    int wid = find_wref_id(r);
    if (wid < 0) return;
    struct CamBasis cb;
    if (!extract_cam(r->mvp, &cb)) return;
    if (gf_abs(cb.r[2]) > 0.03f) return;
    const struct CamBasis *ref_cb = g_wld_cam_ok ? &g_wld_cam : &g_cam;
    if (gf_abs(cb.fx - ref_cb->fx) > ref_cb->fx * 0.02f ||
        gf_abs(cb.fy - ref_cb->fy) > ref_cb->fy * 0.02f) return;
    if (!g_lcam_ok) {
        if (!g_lcam_cand_ok) {
            g_lcam_cand_ok = 1;
            g_lcam_cand_wid = wid;
            g_lcam_cand_wid2 = -1;
            g_lcam_cand_cnt = 1;
            g_lcam_cand_cb = cb;
            return;
        }
        if (wid == g_lcam_cand_wid || wid == g_lcam_cand_wid2) return;
        if (cam_rot_diff(&cb, &g_lcam_cand_cb) > 0.0015f) {
            g_lcam_cand_wid = wid;
            g_lcam_cand_wid2 = -1;
            g_lcam_cand_cnt = 1;
            g_lcam_cand_cb = cb;
            return;
        }
        if (g_lcam_cand_cnt == 1) g_lcam_cand_wid2 = wid;
        g_lcam_cand_cnt++;
        if (g_lcam_cand_cnt >= 3 || !g_wld_cam_ok || cam_rot_diff(&cb, &g_wld_cam) <= 0.40f) {
            g_lcam_ok = 1;
        } else {
            return;
        }
    } else if (cam_rot_diff(&cb, &g_cam) > 0.0015f) {
        return;
    }
    float dr = cam_rot_diff(&cb, &g_cam);
    g_cam = cb;
    if (dr <= 0.0005f) return;
    build_camrel_ex(&cb, r->mvp, r->camrel);
    r->camrel_org[0] = r->camrel[12];
    r->camrel_org[1] = r->camrel[13];
    r->camrel_org[2] = r->camrel[14];
    struct ProgRec *pr = g_cur_prog ? prog_slot(g_cur_prog) : NULL;
    if (pr && pr->is_persp) {
        float inv_fx = 1.0f / g_cam.fx, inv_fy = 1.0f / g_cam.fy;
        if (pr->loc_cam_f >= 0) C_ORIG(Uniform3f, pr->loc_cam_f, g_cam.f[0], g_cam.f[1], g_cam.f[2]);
        if (pr->loc_cam_r >= 0) C_ORIG(Uniform3f, pr->loc_cam_r, g_cam.r[0] * inv_fx, g_cam.r[1] * inv_fx, g_cam.r[2] * inv_fx);
        if (pr->loc_cam_u >= 0) C_ORIG(Uniform3f, pr->loc_cam_u, g_cam.u[0] * inv_fy, g_cam.u[1] * inv_fy, g_cam.u[2] * inv_fy);
        if (pr->loc_to_sh >= 0) {
            build_to_shadow(r->mvp, pr->last_to_sh, 1);
            C_ORIG(UniformMatrix4fv, pr->loc_to_sh, 1, GL_FALSE, pr->last_to_sh);
        }
        if (pr->loc_to_sh_far >= 0 && g_sh_far_on && g_sh_far_ready) {
            float to_sh_far[16];
            build_to_shadow_far(r->mvp, to_sh_far, 1);
            C_ORIG(UniformMatrix4fv, pr->loc_to_sh_far, 1, GL_FALSE, to_sh_far);
        }
    }
    if (dr > 0.005f && g_live_cam_logs < 16) {
        g_live_cam_logs++;
        char lm[160];
        snprintf(lm, sizeof(lm), "live-cam(wref) f=%u dr=%.4f cnt=%d rec=%d",
                 g_frame_id, dr, (int)r->count, rec_idx);
        glog(lm);
    }
}

static void hook_DrawElements(GLenum mode, GLsizei count, GLenum type, const void *indices) {
    mb_try_before_hud(count);
    int sv_rc = g_rec_cnt;
    record_draw(1, mode, count, type, 0, indices);
    if (g_rec_cnt > sv_rc) live_cam_sync_draw(g_rec_cnt - 1);
    int swayed = tsway_apply_before_draw(mode, count, (unsigned long)indices);
    C_ORIG(DrawElements, mode, count, type, indices);
    if (swayed) tsway_restore_after_draw();
}
static void hook_DrawArrays(GLenum mode, GLint first, GLsizei count) {
    mb_try_before_hud(count);
    int sv_rc = g_rec_cnt;
    record_draw(0, mode, count, 0, first, NULL);
    if (g_rec_cnt > sv_rc) live_cam_sync_draw(g_rec_cnt - 1);
    int swayed = tsway_apply_before_draw(mode, count, (unsigned long)first);
    C_ORIG(DrawArrays, mode, first, count);
    if (swayed) tsway_restore_after_draw();
}

struct ModInfo { uintptr_t base, lo, hi; const Elf32_Dyn *dyn; int found; };
static struct ModInfo g_target;
static struct ModInfo g_modern;

static int phdr_cb(struct dl_phdr_info *info, size_t sz, void *data) {
    (void)sz; (void)data;
    if (!info->dlpi_name) return 0;
    struct ModInfo *dst = NULL;
    if (strstr(info->dlpi_name, "libtrainz_ang1gs.so") ||
        strstr(info->dlpi_name, "libtrainz_ang17tgs.so")) dst = &g_target;
    else if (strstr(info->dlpi_name, "libtrainz_modern.so")) dst = &g_modern;
    if (!dst) return 0;
    dst->base = (uintptr_t)info->dlpi_addr;
    dst->lo = UINTPTR_MAX; dst->hi = 0; dst->dyn = NULL;
    for (Elf32_Half i = 0; i < info->dlpi_phnum; i++) {
        const Elf32_Phdr *ph = &info->dlpi_phdr[i];
        if (ph->p_type == PT_LOAD) {
            uintptr_t a = dst->base + ph->p_vaddr, b = a + ph->p_memsz;
            if (a < dst->lo) dst->lo = a;
            if (b > dst->hi) dst->hi = b;
        } else if (ph->p_type == PT_DYNAMIC) {
            dst->dyn = (const Elf32_Dyn *)(dst->base + ph->p_vaddr);
        }
    }
    dst->found = (dst->dyn != NULL);
    return 0;
}

static uintptr_t dyn_ptr(const struct ModInfo *m, Elf32_Addr p) {
    if (!p) return 0;
    if (p >= m->lo && p < m->hi) return (uintptr_t)p;
    return m->base + (uintptr_t)p;
}

struct HookEntry { const char *sym; void *repl; void **orig; };

static int scan_rel(const struct ModInfo *m, const Elf32_Rel *rels, size_t nrel,
                    const Elf32_Sym *syms, const char *strs, size_t strsz,
                    struct HookEntry *hs, size_t nh, int check_modern) {
    long pgsz = sysconf(_SC_PAGESIZE);
    if (pgsz <= 0) pgsz = 4096;
    int patched = 0;
    for (size_t i = 0; i < nrel; i++) {
        unsigned t = ELF32_R_TYPE(rels[i].r_info);
        if (t != R_ARM_GLOB_DAT && t != R_ARM_JUMP_SLOT) continue;
        const Elf32_Sym *sym = &syms[ELF32_R_SYM(rels[i].r_info)];
        if (sym->st_name >= strsz) continue;
        const char *nm = strs + sym->st_name;
        for (size_t k = 0; k < nh; k++) {
            if (strcmp(nm, hs[k].sym) != 0) continue;
            uintptr_t *slot = (uintptr_t *)(m->base + rels[i].r_offset);
            uintptr_t cur = *slot;
            if (check_modern && g_modern.found && strcmp(nm, "glShaderSource") == 0) {
                if (!(cur >= g_modern.lo && cur < g_modern.hi)) return -1;
            }
            if (cur == (uintptr_t)hs[k].repl) continue;
            uintptr_t pg = (uintptr_t)slot & ~((uintptr_t)pgsz - 1);
            if (mprotect((void *)pg, (size_t)pgsz, PROT_READ | PROT_WRITE) != 0) continue;
            *hs[k].orig = (void *)cur;
            *slot = (uintptr_t)hs[k].repl;
            __sync_synchronize();
            patched++;
        }
    }
    return patched;
}

static int g_so_scan_logs = 0;

static int is_sys_lib(const char *nm) {
    if (!nm || !nm[0]) return 1;
    if (strncmp(nm, "/system/", 8) == 0) return 1;
    if (strncmp(nm, "/vendor/", 8) == 0) return 1;
    if (strncmp(nm, "/apex/", 6) == 0) return 1;
    if (strncmp(nm, "/product/", 9) == 0) return 1;
    if (strncmp(nm, "/system_ext/", 12) == 0) return 1;
    if (strncmp(nm, "/odm/", 5) == 0) return 1;
    return 0;
}

static int scan_rel_egl(const struct ModInfo *m, const char *libname,
                        const Elf32_Rel *rels, size_t nrel,
                        const Elf32_Sym *syms, const char *strs, size_t strsz,
                        struct HookEntry *hs, size_t nh) {
    if (nrel > 200000) return 0;
    long pgsz = sysconf(_SC_PAGESIZE);
    if (pgsz <= 0) pgsz = 4096;
    int patched = 0;
    for (size_t i = 0; i < nrel; i++) {
        unsigned t = ELF32_R_TYPE(rels[i].r_info);
        if (t != R_ARM_GLOB_DAT && t != R_ARM_JUMP_SLOT) continue;
        const Elf32_Sym *sym = &syms[ELF32_R_SYM(rels[i].r_info)];
        if (sym->st_name >= strsz) continue;
        const char *nm = strs + sym->st_name;
        for (size_t k = 0; k < nh; k++) {
            if (strcmp(nm, hs[k].sym) != 0) continue;
            uintptr_t *slot = (uintptr_t *)(m->base + rels[i].r_offset);
            uintptr_t cur = *slot;
            if (!cur || cur == (uintptr_t)hs[k].repl) continue;
            uintptr_t pg = (uintptr_t)slot & ~((uintptr_t)pgsz - 1);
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

struct EglScanCtx { int log_libs; int patched; };

static int extra_egl_cb(struct dl_phdr_info *info, size_t sz, void *data) {
    (void)sz;
    struct EglScanCtx *ctx = (struct EglScanCtx *)data;
    const char *nm = info->dlpi_name;
    if (is_sys_lib(nm)) return 0;
    if (strstr(nm, "libtrainz_gfx.so")) return 0;
    if (strstr(nm, "libtrainz_ang1gs.so") || strstr(nm, "libtrainz_ang17tgs.so")) return 0;
    if (ctx->log_libs && g_so_scan_logs < 24) {
        g_so_scan_logs++;
        char lmsg[320];
        snprintf(lmsg, sizeof(lmsg), "so-scan %s", nm);
        glog(lmsg);
    }
    struct ModInfo mi;
    memset(&mi, 0, sizeof(mi));
    mi.base = (uintptr_t)info->dlpi_addr;
    mi.lo = UINTPTR_MAX;
    for (Elf32_Half i = 0; i < info->dlpi_phnum; i++) {
        const Elf32_Phdr *ph = &info->dlpi_phdr[i];
        if (ph->p_type == PT_LOAD) {
            uintptr_t a = mi.base + ph->p_vaddr, b = a + ph->p_memsz;
            if (a < mi.lo) mi.lo = a;
            if (b > mi.hi) mi.hi = b;
        } else if (ph->p_type == PT_DYNAMIC) {
            mi.dyn = (const Elf32_Dyn *)(mi.base + ph->p_vaddr);
        }
    }
    if (!mi.dyn) return 0;
    uintptr_t str_p = 0, sym_p = 0, rel_p = 0, jmp_p = 0;
    size_t str_sz = 0, rel_sz = 0, jmp_sz = 0;
    for (const Elf32_Dyn *d = mi.dyn; d->d_tag != DT_NULL; d++) {
        switch (d->d_tag) {
            case DT_STRTAB: str_p = dyn_ptr(&mi, d->d_un.d_ptr); break;
            case DT_STRSZ: str_sz = d->d_un.d_val; break;
            case DT_SYMTAB: sym_p = dyn_ptr(&mi, d->d_un.d_ptr); break;
            case DT_REL: rel_p = dyn_ptr(&mi, d->d_un.d_ptr); break;
            case DT_RELSZ: rel_sz = d->d_un.d_val; break;
            case DT_JMPREL: jmp_p = dyn_ptr(&mi, d->d_un.d_ptr); break;
            case DT_PLTRELSZ: jmp_sz = d->d_un.d_val; break;
            default: break;
        }
    }
    if (!str_p || !sym_p || !str_sz) return 0;
    struct HookEntry hs_egl[] = {
        { "eglChooseConfig", (void *)hook_eglChooseConfig, (void **)&g_orig_eglChooseConfig },
        { "eglSwapBuffers",  (void *)hook_eglSwapBuffers,  (void **)&g_orig_eglSwapBuffers },
    };
    if (rel_p && rel_sz) {
        ctx->patched += scan_rel_egl(&mi, nm, (const Elf32_Rel *)rel_p, rel_sz / sizeof(Elf32_Rel),
                                     (const Elf32_Sym *)sym_p, (const char *)str_p, str_sz, hs_egl, 2);
    }
    if (jmp_p && jmp_sz) {
        ctx->patched += scan_rel_egl(&mi, nm, (const Elf32_Rel *)jmp_p, jmp_sz / sizeof(Elf32_Rel),
                                     (const Elf32_Sym *)sym_p, (const char *)str_p, str_sz, hs_egl, 2);
    }
    return 0;
}

static void scan_extra_egl_hooks(int log_libs) {
    struct EglScanCtx ctx = { log_libs, 0 };
    dl_iterate_phdr(extra_egl_cb, &ctx);
    if (log_libs) {
        char emsg[160];
        snprintf(emsg, sizeof(emsg), "egl-scan patched=%d swap=%d cfg=%d",
                 ctx.patched, g_orig_eglSwapBuffers != NULL, g_orig_eglChooseConfig != NULL);
        glog(emsg);
    }
}

static int try_install(int wait_modern) {
    memset(&g_target, 0, sizeof(g_target));
    memset(&g_modern, 0, sizeof(g_modern));
    dl_iterate_phdr(phdr_cb, NULL);
    if (!g_target.found) return 0;

    uintptr_t str_p = 0, sym_p = 0, rel_p = 0, jmp_p = 0;
    size_t str_sz = 0, rel_sz = 0, jmp_sz = 0;
    for (const Elf32_Dyn *d = g_target.dyn; d->d_tag != DT_NULL; d++) {
        switch (d->d_tag) {
            case DT_STRTAB: str_p = dyn_ptr(&g_target, d->d_un.d_ptr); break;
            case DT_STRSZ: str_sz = d->d_un.d_val; break;
            case DT_SYMTAB: sym_p = dyn_ptr(&g_target, d->d_un.d_ptr); break;
            case DT_REL: rel_p = dyn_ptr(&g_target, d->d_un.d_ptr); break;
            case DT_RELSZ: rel_sz = d->d_un.d_val; break;
            case DT_JMPREL: jmp_p = dyn_ptr(&g_target, d->d_un.d_ptr); break;
            case DT_PLTRELSZ: jmp_sz = d->d_un.d_val; break;
            default: break;
        }
    }
    if (!str_p || !sym_p || !str_sz) return 0;

    struct HookEntry hs[] = {
        { "glShaderSource",               (void *)hook_ShaderSource,               (void **)&g_orig_ShaderSource },
        { "glCompileShader",              (void *)hook_CompileShader,              (void **)&g_orig_CompileShader },
        { "glAttachShader",               (void *)hook_AttachShader,               (void **)&g_orig_AttachShader },
        { "glLinkProgram",                (void *)hook_LinkProgram,                (void **)&g_orig_LinkProgram },
        { "glUseProgram",                 (void *)hook_UseProgram,                 (void **)&g_orig_UseProgram },
        { "glUniformMatrix4fv",           (void *)hook_UniformMatrix4fv,           (void **)&g_orig_UniformMatrix4fv },
        { "glUniform3fv",                 (void *)hook_Uniform3fv,                 (void **)&g_orig_Uniform3fv },
        { "glUniform3f",                  (void *)hook_Uniform3f,                  (void **)&g_orig_Uniform3f },
        { "glUniform1i",                  (void *)hook_Uniform1i,                  (void **)&g_orig_Uniform1i },
        { "glUniform1f",                  (void *)hook_Uniform1f,                  (void **)&g_orig_Uniform1f },
        { "glVertexAttribPointer",        (void *)hook_VertexAttribPointer,        (void **)&g_orig_VertexAttribPointer },
        { "glEnableVertexAttribArray",    (void *)hook_EnableVertexAttribArray,    (void **)&g_orig_EnableVertexAttribArray },
        { "glDisableVertexAttribArray",   (void *)hook_DisableVertexAttribArray,   (void **)&g_orig_DisableVertexAttribArray },
        { "glBindBuffer",                 (void *)hook_BindBuffer,                 (void **)&g_orig_BindBuffer },
        { "glBufferData",                 (void *)hook_BufferData,                 (void **)&g_orig_BufferData },
        { "glDeleteBuffers",              (void *)hook_DeleteBuffers,              (void **)&g_orig_DeleteBuffers },
        { "glActiveTexture",              (void *)hook_ActiveTexture,              (void **)&g_orig_ActiveTexture },
        { "glBindTexture",                (void *)hook_BindTexture,                (void **)&g_orig_BindTexture },
        { "glTexParameteri",              (void *)hook_TexParameteri,              (void **)&g_orig_TexParameteri },
        { "eglChooseConfig",              (void *)hook_eglChooseConfig,              (void **)&g_orig_eglChooseConfig },
        { "eglSwapBuffers",               (void *)hook_eglSwapBuffers,               (void **)&g_orig_eglSwapBuffers },
        { "glViewport",                   (void *)hook_Viewport,                   (void **)&g_orig_Viewport },
        { "glEnable",                     (void *)hook_Enable,                     (void **)&g_orig_Enable },
        { "glDisable",                    (void *)hook_Disable,                    (void **)&g_orig_Disable },
        { "glDepthMask",                  (void *)hook_DepthMask,                  (void **)&g_orig_DepthMask },
        { "glClear",                      (void *)hook_Clear,                      (void **)&g_orig_Clear },
        { "glDrawElements",               (void *)hook_DrawElements,               (void **)&g_orig_DrawElements },
        { "glDrawArrays",                 (void *)hook_DrawArrays,                 (void **)&g_orig_DrawArrays },
    };
    size_t nh = sizeof(hs) / sizeof(hs[0]);
    if (wait_modern && g_modern.found && rel_p && rel_sz) {
        int chk = scan_rel(&g_target, (const Elf32_Rel *)rel_p, rel_sz / sizeof(Elf32_Rel),
                           (const Elf32_Sym *)sym_p, (const char *)str_p, str_sz, hs, 1, 1);
        if (chk < 0) return 0;
        g_installed = 1;
    }
    int tot = 0;
    if (rel_p && rel_sz) {
        int r = scan_rel(&g_target, (const Elf32_Rel *)rel_p, rel_sz / sizeof(Elf32_Rel),
                         (const Elf32_Sym *)sym_p, (const char *)str_p, str_sz, hs, nh, 0);
        if (r > 0) tot += r;
    }
    if (jmp_p && jmp_sz) {
        int r = scan_rel(&g_target, (const Elf32_Rel *)jmp_p, jmp_sz / sizeof(Elf32_Rel),
                         (const Elf32_Sym *)sym_p, (const char *)str_p, str_sz, hs, nh, 0);
        if (r > 0) tot += r;
    }
    if (tot > 0) {
        g_installed = 1;
        if (g_modern.found) {
            g_mod_vp = ((uintptr_t)g_orig_Viewport >= g_modern.lo && (uintptr_t)g_orig_Viewport < g_modern.hi);
            g_mod_sh = ((uintptr_t)g_orig_ShaderSource >= g_modern.lo && (uintptr_t)g_orig_ShaderSource < g_modern.hi);
            g_mod_m4 = ((uintptr_t)g_orig_UniformMatrix4fv >= g_modern.lo && (uintptr_t)g_orig_UniformMatrix4fv < g_modern.hi);
        }
        char miss[128];
        size_t mp = 0;
        miss[0] = '\0';
        for (size_t k = 0; k < nh; k++) {
            if (*hs[k].orig == NULL && mp + strlen(hs[k].sym) + 2 < sizeof(miss)) {
                mp += (size_t)snprintf(miss + mp, sizeof(miss) - mp, "%s ", hs[k].sym);
            }
        }
        char msg[320];
        snprintf(msg, sizeof(msg),
                 "installed %d/%u GOT hooks (modern=%d dump=%d clear=%d m4=%d vp=%d bd=%d) miss=[%s]",
                 tot, (unsigned)nh, g_modern.found, g_cfg_dump,
                 g_orig_Clear != NULL, g_orig_UniformMatrix4fv != NULL,
                 g_orig_VertexAttribPointer != NULL, g_orig_BindBuffer != NULL, miss);
        glog(msg);
    }
    if (g_installed && !g_orig_eglSwapBuffers) scan_extra_egl_hooks(1);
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
        scan_extra_egl_hooks(0);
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
