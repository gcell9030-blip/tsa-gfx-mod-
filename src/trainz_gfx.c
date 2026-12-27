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

typedef void (*pfn_ShaderSource)(GLuint, GLsizei, const GLchar *const *, const GLint *);
typedef void (*pfn_CompileShader)(GLuint);
typedef void (*pfn_UseProgram)(GLuint);
typedef void (*pfn_DrawElements)(GLenum, GLsizei, GLenum, const void *);
typedef void (*pfn_DrawArrays)(GLenum, GLint, GLsizei);

static pfn_ShaderSource g_orig_ShaderSource = NULL;
static pfn_CompileShader g_orig_CompileShader = NULL;
static pfn_UseProgram g_orig_UseProgram = NULL;
static pfn_DrawElements g_orig_DrawElements = NULL;
static pfn_DrawArrays g_orig_DrawArrays = NULL;

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_installed = 0;
static int g_cfg_enabled = 1;
static int g_cfg_dump = 0;
static int g_cfg_log = 1;
static int g_shadow_mode = 0;
static uint32_t g_prog_ver = 1;
static struct timespec g_t0;
static int g_t0_ok = 0;
static GLuint g_cur_prog = 0;
static uint64_t g_draw_cnt = 0;

struct ShRec {
    GLuint id;
    int overridden;
    char name[64];
    char *orig_src;
};
#define SH_CAP 256
static struct ShRec g_sh[SH_CAP];

struct ProgRec {
    GLuint prog;
    uint32_t ver;
    GLint loc_time;
};
#define PROG_CAP 256
static struct ProgRec g_pc[PROG_CAP];

static void glog(const char *msg) {
    __android_log_print(ANDROID_LOG_INFO, TAG, "%s", msg);
    if (!g_cfg_log) return;
    FILE *f = fopen(LOG_PATH, "a");
    if (f) {
        fprintf(f, "%s\n", msg);
        fclose(f);
    }
}

static void load_cfg(void) {
    mkdir(BASE_DIR, 0755);
    if (access(BASE_DIR "/gfx_dump.flag", F_OK) == 0) g_cfg_dump = 1;
    FILE *f = fopen(CFG_PATH, "r");
    if (!f) return;
    char line[128];
    while (fgets(line, sizeof(line), f)) {
        char *eq = strchr(line, '=');
        if (!eq) continue;
        *eq = '\0';
        char *k = line;
        char *v = eq + 1;
        while (*k == ' ' || *k == '\t') k++;
        if (strcmp(k, "enabled") == 0) g_cfg_enabled = atoi(v) != 0;
        else if (strcmp(k, "dump") == 0) g_cfg_dump = atoi(v) != 0;
        else if (strcmp(k, "log") == 0) g_cfg_log = atoi(v) != 0;
        else if (strcmp(k, "shadow_mode") == 0) g_shadow_mode = atoi(v);
    }
    fclose(f);
}

static float get_time_sec(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    if (!g_t0_ok) {
        g_t0 = now;
        g_t0_ok = 1;
        return 0.0f;
    }
    double dt = (double)(now.tv_sec - g_t0.tv_sec)
              + (double)(now.tv_nsec - g_t0.tv_nsec) * 1e-9;
    return (float)dt;
}

static uint32_t fnv1a(const char *s, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint8_t)s[i];
        h *= 16777619u;
    }
    return h;
}

static void pick_name(const char *src, size_t len, char *out, size_t osz) {
    const char *p = src;
    const char *end = src + len;
    int lines = 0;
    while (p < end && lines < 80) {
        const char *nl = memchr(p, '\n', (size_t)(end - p));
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
                    memcpy(out, sl, nsz);
                    out[nsz] = '\0';
                    return;
                }
            }
        }
        if (lsz > 6 && p[0] == '#' && p[1] == ' ') {
            const char *q = p + 2;
            size_t qsz = lsz - 2;
            if (qsz > 4 && (memcmp(q + qsz - 4, "_vsh", 4) == 0 ||
                            memcmp(q + qsz - 4, "_fsh", 4) == 0)) {
                if (qsz < osz) {
                    memcpy(out, q, qsz);
                    out[qsz - 4] = '.';
                    out[qsz] = '\0';
                    return;
                }
            }
        }
        if (!nl) break;
        p = nl + 1;
        lines++;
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
    if (sz <= 0 || (size_t)sz > MAX_SH_BYTES) {
        fclose(f);
        return NULL;
    }
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) {
        fclose(f);
        return NULL;
    }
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
        if (strncmp(p, m, mlen) == 0 && !isalnum((unsigned char)p[mlen]) && p[mlen] != '_') {
            return 1;
        }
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

static struct ShRec *sh_slot(GLuint id) {
    for (int i = 0; i < SH_CAP; i++) {
        if (g_sh[i].id == id) return &g_sh[i];
    }
    for (int i = 0; i < SH_CAP; i++) {
        if (g_sh[i].id == 0) return &g_sh[i];
    }
    return &g_sh[id % SH_CAP];
}

static void dump_shader(const char *name, const char *src, size_t len) {
    if (!g_cfg_dump) return;
    mkdir(DUMP_DIR, 0755);
    char path[256];
    snprintf(path, sizeof(path), DUMP_DIR "/%s", name);
    if (access(path, F_OK) == 0) return;
    FILE *f = fopen(path, "wb");
    if (f) {
        fwrite(src, 1, len, f);
        fclose(f);
    }
}

static void hook_ShaderSource(GLuint shader, GLsizei count,
                              const GLchar *const *string, const GLint *length) {
    pfn_ShaderSource orig = g_orig_ShaderSource ? g_orig_ShaderSource : glShaderSource;
    if (!g_cfg_enabled || count <= 0 || !string) {
        orig(shader, count, string, length);
        return;
    }
    size_t total = 0;
    for (GLsizei i = 0; i < count; i++) {
        if (!string[i]) continue;
        total += (length && length[i] >= 0) ? (size_t)length[i] : strlen(string[i]);
    }
    if (total == 0 || total > MAX_SH_BYTES) {
        orig(shader, count, string, length);
        return;
    }
    char *src = (char *)malloc(total + 1);
    if (!src) {
        orig(shader, count, string, length);
        return;
    }
    size_t off = 0;
    for (GLsizei i = 0; i < count; i++) {
        if (!string[i]) continue;
        size_t n = (length && length[i] >= 0) ? (size_t)length[i] : strlen(string[i]);
        memcpy(src + off, string[i], n);
        off += n;
    }
    src[off] = '\0';

    char name[64];
    pick_name(src, off, name, sizeof(name));
    if (is_ui_shader(name, src)) {
        free(src);
        orig(shader, count, string, length);
        return;
    }
    dump_shader(name, src, off);

    char ov_path[256];
    snprintf(ov_path, sizeof(ov_path), SH_DIR "/%s", name);
    size_t ov_len = 0;
    char *ov = read_text_file(ov_path, &ov_len);
    if (!ov) {
        pthread_mutex_lock(&g_mu);
        struct ShRec *r = sh_slot(shader);
        if (r->orig_src) { free(r->orig_src); r->orig_src = NULL; }
        r->id = shader;
        r->overridden = 0;
        snprintf(r->name, sizeof(r->name), "%s", name);
        pthread_mutex_unlock(&g_mu);
        free(src);
        orig(shader, count, string, length);
        return;
    }

    char *merged = merge_defines(src, ov, ov_len);
    free(ov);
    if (!merged) {
        free(src);
        orig(shader, count, string, length);
        return;
    }
    pthread_mutex_lock(&g_mu);
    struct ShRec *r = sh_slot(shader);
    if (r->orig_src) free(r->orig_src);
    r->id = shader;
    r->overridden = 1;
    r->orig_src = src;
    snprintf(r->name, sizeof(r->name), "%s", name);
    pthread_mutex_unlock(&g_mu);

    char msg[128];
    snprintf(msg, sizeof(msg), "override %s (shader=%u)", name, shader);
    glog(msg);
    const GLchar *arr[1] = { merged };
    orig(shader, 1, arr, NULL);
    free(merged);
}

static void hook_CompileShader(GLuint shader) {
    pfn_CompileShader orig = g_orig_CompileShader ? g_orig_CompileShader : glCompileShader;
    orig(shader);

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
        char logbuf[512];
        logbuf[0] = '\0';
        glGetShaderInfoLog(shader, (GLsizei)sizeof(logbuf), NULL, logbuf);
        char msg[640];
        snprintf(msg, sizeof(msg), "compile FAIL %s -> fallback: %s", name, logbuf);
        glog(msg);
        if (fallback) {
            pfn_ShaderSource ss = g_orig_ShaderSource ? g_orig_ShaderSource : glShaderSource;
            const GLchar *arr[1] = { fallback };
            ss(shader, 1, arr, NULL);
            orig(shader);
        }
    }
    if (fallback) free(fallback);
}

static void hook_UseProgram(GLuint program) {
    pfn_UseProgram orig = g_orig_UseProgram ? g_orig_UseProgram : glUseProgram;
    orig(program);
    g_cur_prog = program;
    if (!g_cfg_enabled || program == 0) return;

    struct ProgRec *pr = &g_pc[program & (PROG_CAP - 1)];
    if (pr->prog != program || pr->ver != g_prog_ver) {
        pr->prog = program;
        pr->ver = g_prog_ver;
        pr->loc_time = glGetUniformLocation(program, "uGfxTime");
    }
    if (pr->loc_time >= 0) {
        glUniform1f(pr->loc_time, get_time_sec());
    }
}

static void hook_DrawElements(GLenum mode, GLsizei count, GLenum type, const void *indices) {
    pfn_DrawElements orig = g_orig_DrawElements ? g_orig_DrawElements : glDrawElements;
    g_draw_cnt++;
    (void)g_shadow_mode;
    orig(mode, count, type, indices);
}

static void hook_DrawArrays(GLenum mode, GLint first, GLsizei count) {
    pfn_DrawArrays orig = g_orig_DrawArrays ? g_orig_DrawArrays : glDrawArrays;
    g_draw_cnt++;
    orig(mode, first, count);
}

struct ModInfo {
    uintptr_t base, lo, hi;
    const Elf32_Dyn *dyn;
    int found;
};

static struct ModInfo g_target;
static struct ModInfo g_modern;

static int phdr_cb(struct dl_phdr_info *info, size_t sz, void *data) {
    (void)sz; (void)data;
    if (!info->dlpi_name) return 0;
    struct ModInfo *dst = NULL;
    if (strstr(info->dlpi_name, "libtrainz_ang1gs.so") ||
        strstr(info->dlpi_name, "libtrainz_ang17tgs.so")) {
        dst = &g_target;
    } else if (strstr(info->dlpi_name, "libtrainz_modern.so")) {
        dst = &g_modern;
    }
    if (!dst) return 0;
    dst->base = (uintptr_t)info->dlpi_addr;
    dst->lo = UINTPTR_MAX;
    dst->hi = 0;
    dst->dyn = NULL;
    for (Elf32_Half i = 0; i < info->dlpi_phnum; i++) {
        const Elf32_Phdr *ph = &info->dlpi_phdr[i];
        if (ph->p_type == PT_LOAD) {
            uintptr_t a = dst->base + ph->p_vaddr;
            uintptr_t b = a + ph->p_memsz;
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

struct HookEntry {
    const char *sym;
    void *repl;
    void **orig;
};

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
            if (mprotect((void *)pg, (size_t)pgsz, PROT_READ | PROT_WRITE) != 0) {
                char msg[96];
                snprintf(msg, sizeof(msg), "mprotect fail %s errno=%d", nm, errno);
                glog(msg);
                continue;
            }
            *hs[k].orig = (void *)cur;
            *slot = (uintptr_t)hs[k].repl;
            __sync_synchronize();
            patched++;
        }
    }
    return patched;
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
        { "glShaderSource",  (void *)hook_ShaderSource,  (void **)&g_orig_ShaderSource },
        { "glCompileShader", (void *)hook_CompileShader, (void **)&g_orig_CompileShader },
        { "glUseProgram",    (void *)hook_UseProgram,    (void **)&g_orig_UseProgram },
        { "glDrawElements",  (void *)hook_DrawElements,  (void **)&g_orig_DrawElements },
        { "glDrawArrays",    (void *)hook_DrawArrays,    (void **)&g_orig_DrawArrays },
    };
    size_t nh = sizeof(hs) / sizeof(hs[0]);
    if (wait_modern && g_modern.found && rel_p && rel_sz) {
        int chk = scan_rel(&g_target, (const Elf32_Rel *)rel_p, rel_sz / sizeof(Elf32_Rel),
                           (const Elf32_Sym *)sym_p, (const char *)str_p, str_sz,
                           hs, 1, 1);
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
        char msg[128];
        snprintf(msg, sizeof(msg), "installed %d GOT hooks (modern=%d dump=%d)",
                 tot, g_modern.found, g_cfg_dump);
        glog(msg);
    }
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
