// Quarry: the menu you get from plain `quarry`, a chat in the terminal that talks to the
// running server, and a model store like Ollama's: `quarry pull NAME` saves models by name in
// ~/models/quarry (QUARRY_MODELS), `quarry list`, `quarry rm`, and names work for -m.
// Models a local Ollama install already has are used too, when Quarry runs their architecture:
// they are linked into the store (no second copy), and pulls reuse Ollama's blobs.
#define _GNU_SOURCE
#pragma GCC diagnostic ignored "-Wformat-truncation"   // paths are cut at the buffer size on purpose
#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

#include "launch.h"
#include "qgguf.h"
#include "quants.h"

#define B_ "\x1b[1m"
#define D_ "\x1b[2m"
#define A_ "\x1b[38;5;179m"   // Quarry amber
#define G_ "\x1b[32m"
#define R_ "\x1b[31m"
#define N_ "\x1b[0m"

static const char *ARCHS[] = {"qwen4exp", "qwen35moe", "qwen3moe", "mellum", "lfm2moe", "minicpm5_moe", "laguna", "inkling2_loop", NULL};

int quarry_arch_ok(const char *a) {
    for (int i = 0; a && ARCHS[i]; i++)
        if (!strcmp(a, ARCHS[i])) return 1;
    return 0;
}

static void arch_list(char *o, size_t n) {
    o[0] = 0;
    for (int i = 0; ARCHS[i]; i++) {
        if (i) strncat(o, ", ", n - strlen(o) - 1);
        strncat(o, ARCHS[i], n - strlen(o) - 1);
    }
}

// ---------------------------------------------------------------- small helpers

static const char *home_dir(void) {
    const char *h = getenv("HOME");
    return h && *h ? h : "/tmp";
}

static void store_dir(char *o, size_t n) {
    const char *e = getenv("QUARRY_MODELS");
    if (e && *e) snprintf(o, n, "%s", e);
    else snprintf(o, n, "%s/models/quarry", home_dir());   // with your other models, never inside Quarry's install
}
// where earlier versions saved pulled models: still read
static void old_store_dir(char *o, size_t n) { snprintf(o, n, "%s/.quarry/models", home_dir()); }
// the server's pid and log when it runs without systemd
static void state_dir(char *o, size_t n) {
    const char *x = getenv("XDG_STATE_HOME");
    if (x && *x) snprintf(o, n, "%s/quarry", x);
    else snprintf(o, n, "%s/.local/state/quarry", home_dir());
}

static void conf_path(char *o, size_t n) {
    const char *x = getenv("XDG_CONFIG_HOME");
    if (x && *x) snprintf(o, n, "%s/quarry/quarry.env", x);
    else snprintf(o, n, "%s/.config/quarry/quarry.env", home_dir());
}

static void unit_path(char *o, size_t n) {
    const char *x = getenv("XDG_CONFIG_HOME");
    if (x && *x) snprintf(o, n, "%s/systemd/user/quarry.service", x);
    else snprintf(o, n, "%s/.config/systemd/user/quarry.service", home_dir());
}

static int mkdirs(const char *path) {
    char b[4096];
    snprintf(b, sizeof b, "%s", path);
    for (char *s = b + 1; *s; s++)
        if (*s == '/') { *s = 0; mkdir(b, 0755); *s = '/'; }
    return mkdir(b, 0755) && errno != EEXIST ? -1 : 0;
}

static int is_file(const char *p) {
    struct stat st;
    return !stat(p, &st) && S_ISREG(st.st_mode);
}

static void self_exe(char *o, size_t n) {
    ssize_t len = readlink("/proc/self/exe", o, n - 1);
    if (len <= 0) snprintf(o, n, "quarry");
    else o[len] = 0;
}

static int term_cols(void) {
    struct winsize w;
    return !ioctl(1, TIOCGWINSZ, &w) && w.ws_col > 20 ? w.ws_col : 80;
}

static int term_rows(void) {
    struct winsize w;
    return !ioctl(1, TIOCGWINSZ, &w) && w.ws_row > 8 ? w.ws_row : 24;
}

// run a program (no shell); quiet sends its output to /dev/null. Returns its exit code.
static int run_argv(char *const av[], int quiet) {
    fflush(stdout);
    pid_t p = fork();
    if (p < 0) return -1;
    if (!p) {
        if (quiet) {
            int fd = open("/dev/null", O_RDWR);
            if (fd >= 0) { dup2(fd, 1); dup2(fd, 2); }
        }
        execvp(av[0], av);
        _exit(127);
    }
    int st = 0;
    while (waitpid(p, &st, 0) < 0 && errno == EINTR) {}
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

// run a program and return what it printed (NULL if it failed); stderr is dropped
static char *run_capture(char *const av[], size_t *len) {
    int fds[2];
    if (pipe(fds)) return NULL;
    fflush(stdout);
    pid_t p = fork();
    if (p < 0) { close(fds[0]); close(fds[1]); return NULL; }
    if (!p) {
        close(fds[0]);
        dup2(fds[1], 1);
        int fd = open("/dev/null", O_WRONLY);
        if (fd >= 0) dup2(fd, 2);
        execvp(av[0], av);
        _exit(127);
    }
    close(fds[1]);
    size_t cap = 1 << 16, n = 0;
    char *b = malloc(cap);
    for (;;) {
        if (n + 4096 >= cap) b = realloc(b, cap *= 2);
        ssize_t r = read(fds[0], b + n, cap - n - 1);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        n += r;
    }
    close(fds[0]);
    b[n] = 0;
    int st = 0;
    while (waitpid(p, &st, 0) < 0 && errno == EINTR) {}
    if (!WIFEXITED(st) || WEXITSTATUS(st)) { free(b); return NULL; }
    if (len) *len = n;
    return b;
}

// start a program in the background, detached from this terminal
static void spawn_detached(char *const av[]) {
    pid_t p = fork();
    if (p) { if (p > 0) waitpid(p, NULL, 0); return; }
    if (fork()) _exit(0);
    setsid();
    int fd = open("/dev/null", O_RDWR);
    if (fd >= 0) { dup2(fd, 0); dup2(fd, 1); dup2(fd, 2); }
    execvp(av[0], av);
    _exit(127);
}

static int have_cmd(const char *c) {
    const char *path = getenv("PATH");
    if (!path) return 0;
    char buf[4096];
    for (const char *s = path; *s;) {
        const char *e = strchr(s, ':');
        size_t l = e ? (size_t)(e - s) : strlen(s);
        snprintf(buf, sizeof buf, "%.*s/%s", (int)l, s, c);
        if (!access(buf, X_OK)) return 1;
        if (!e) break;
        s = e + 1;
    }
    return 0;
}

// ---------------------------------------------------------------- JSON (just enough)

// the value of "key" between b and e: a string (unescaped) or a bare number/word. 1 if found
static int jget(const char *b, const char *e, const char *key, char *out, size_t cap) {
    char k[80];
    snprintf(k, sizeof k, "\"%s\"", key);
    const size_t kl = strlen(k);
    for (const char *p = b; p + kl <= e; p++) {
        if (memcmp(p, k, kl)) continue;
        const char *q = p + kl;
        while (q < e && (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r')) q++;
        if (q >= e || *q != ':') continue;
        q++;
        while (q < e && (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r')) q++;
        size_t n = 0;
        if (q < e && *q == '"') {
            q++;
            while (q < e && *q != '"') {
                char c = *q++;
                if (c == '\\' && q < e) {
                    c = *q++;
                    if (c == 'n') c = '\n';
                    else if (c == 't') c = '\t';
                    else if (c == 'r') c = '\r';
                    else if (c == 'u' && q + 4 <= e) {
                        char h[5] = {q[0], q[1], q[2], q[3], 0};
                        unsigned cp = (unsigned)strtoul(h, NULL, 16);
                        q += 4;
                        if (cp >= 0xD800 && cp < 0xDC00 && q + 6 <= e && q[0] == '\\' && q[1] == 'u') {   // surrogate pair
                            char h2[5] = {q[2], q[3], q[4], q[5], 0};
                            unsigned lo = (unsigned)strtoul(h2, NULL, 16);
                            if (lo >= 0xDC00 && lo < 0xE000) { cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00); q += 6; }
                        }
                        char u[4];
                        int ul;
                        if (cp < 0x80) { u[0] = cp; ul = 1; }
                        else if (cp < 0x800) { u[0] = 0xC0 | cp >> 6; u[1] = 0x80 | (cp & 63); ul = 2; }
                        else if (cp < 0x10000) { u[0] = 0xE0 | cp >> 12; u[1] = 0x80 | (cp >> 6 & 63); u[2] = 0x80 | (cp & 63); ul = 3; }
                        else { u[0] = 0xF0 | cp >> 18; u[1] = 0x80 | (cp >> 12 & 63); u[2] = 0x80 | (cp >> 6 & 63); u[3] = 0x80 | (cp & 63); ul = 4; }
                        for (int i = 0; i < ul && n + 1 < cap; i++) out[n++] = u[i];
                        continue;
                    }
                }
                if (n + 1 < cap) out[n++] = c;
            }
        } else {
            while (q < e && n + 1 < cap && (isalnum((unsigned char)*q) || *q == '-' || *q == '.' || *q == '+')) out[n++] = *q++;
        }
        out[n] = 0;
        return 1;
    }
    return 0;
}

// a string as a JSON string literal (with the quotes), appended to a growing buffer
typedef struct { char *p; size_t n, cap; } sbuf_t;
static void sb_add(sbuf_t *b, const char *s, size_t l) {
    if (b->n + l + 1 > b->cap) {
        b->cap = (b->n + l + 1) * 2 + 256;
        b->p = realloc(b->p, b->cap);
    }
    memcpy(b->p + b->n, s, l);
    b->n += l;
    b->p[b->n] = 0;
}
static void sb_str(sbuf_t *b, const char *s) { sb_add(b, s, strlen(s)); }
static void sb_json(sbuf_t *b, const char *s) {
    sb_add(b, "\"", 1);
    for (; *s; s++) {
        unsigned char c = *s;
        char e[8];
        if (c == '"' || c == '\\') { e[0] = '\\'; e[1] = c; sb_add(b, e, 2); }
        else if (c == '\n') sb_add(b, "\\n", 2);
        else if (c == '\r') sb_add(b, "\\r", 2);
        else if (c == '\t') sb_add(b, "\\t", 2);
        else if (c < 0x20) { snprintf(e, sizeof e, "\\u%04x", c); sb_add(b, e, 6); }
        else sb_add(b, (const char *)&c, 1);
    }
    sb_add(b, "\"", 1);
}

// ---------------------------------------------------------------- settings file (quarry.env)

static int conf_get(const char *key, char *out, size_t n) {
    char p[4096], line[4096];
    conf_path(p, sizeof p);
    FILE *f = fopen(p, "r");
    if (!f) return 0;
    const size_t kl = strlen(key);
    int found = 0;
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, key, kl) || line[kl] != '=') continue;
        char *v = line + kl + 1;
        v[strcspn(v, "\r\n")] = 0;
        size_t vl = strlen(v);
        if (vl >= 2 && (v[0] == '"' || v[0] == '\'') && v[vl - 1] == v[0]) { v[vl - 1] = 0; v++; }
        snprintf(out, n, "%s", v);
        found = 1;   // the last one wins, as in systemd
    }
    fclose(f);
    return found;
}

// set key=val (val NULL removes it), keeping the other lines
static int conf_set(const char *key, const char *val) {
    char p[4096], tmp[4200], line[4096];
    conf_path(p, sizeof p);
    char dir[4096];
    snprintf(dir, sizeof dir, "%s", p);
    *strrchr(dir, '/') = 0;
    mkdirs(dir);
    snprintf(tmp, sizeof tmp, "%s.tmp", p);
    FILE *f = fopen(p, "r"), *o = fopen(tmp, "w");
    if (!o) { if (f) fclose(f); return -1; }
    const size_t kl = strlen(key);
    int done = 0;
    if (!f) fprintf(o, "# Quarry settings (the quarry menu and the quarry.service user unit read this)\n");
    while (f && fgets(line, sizeof line, f)) {
        if (!strncmp(line, key, kl) && line[kl] == '=') {
            if (val && !done) fprintf(o, strchr(val, ' ') ? "%s=\"%s\"\n" : "%s=%s\n", key, val);
            done = 1;
            continue;
        }
        fputs(line, o);
    }
    if (val && !done) fprintf(o, strchr(val, ' ') ? "%s=\"%s\"\n" : "%s=%s\n", key, val);
    if (f) fclose(f);
    fclose(o);
    return rename(tmp, p);
}

static int conf_port(void) {
    char v[32];
    return conf_get("QUARRY_PORT", v, sizeof v) && atoi(v) > 0 ? atoi(v) : 8090;
}

// ---------------------------------------------------------------- GGUF facts

// architecture, file size and expert bytes of a GGUF (0 if it cannot be read)
static int gguf_facts(const char *path, char *arch, size_t an, double *gb, double *exp_gb) {
    qg_file g;
    arch[0] = 0;
    int fd = open(path, O_RDONLY);   // qg_open prints on failure: check first that it is a GGUF
    char magic[4] = {0};
    if (fd < 0) return 0;
    int ok = read(fd, magic, 4) == 4 && !memcmp(magic, "GGUF", 4);
    close(fd);
    if (!ok || qg_open(&g, path)) return 0;
    const char *a = qg_get_str(&g, "general.architecture");
    snprintf(arch, an, "%s", a ? a : "?");
    uint64_t ex = 0;
    int bad = -1;
    for (int j = 0; j < g.n_tensors; j++) {
        if (strstr(g.tensors[j].name, "_exps.")) ex += g.tensors[j].nbytes;
        if (bad < 0 && !q_type_runnable(g.tensors[j].type)) bad = g.tensors[j].type;
    }
    if (bad >= 0) snprintf(arch, an, "%s (%s)", a ? a : "?", qg_type_name(bad));   // not runnable: no longer a plain arch name
    if (gb) *gb = g.file_size / 1e9;
    if (exp_gb) *exp_gb = ex / 1e9;
    qg_close(&g);
    return 1;
}

// ---------------------------------------------------------------- model names (Ollama style)

typedef struct { char host[128], ns[128], repo[160], tag[128]; } mref;

// qwen3.6:35b -> registry.ollama.ai/library/qwen3.6:35b; user/m:t; hf.co/user/repo:Q4_K_M
static int parse_ref(const char *s, mref *r) {
    char b[512];
    if (!s || !*s || strlen(s) >= sizeof b) return -1;
    for (const char *c = s; *c; c++)
        if (!isalnum((unsigned char)*c) && !strchr("._-/:", *c)) return -1;
    snprintf(b, sizeof b, "%s", s);
    char *slash = strrchr(b, '/'), *colon = strrchr(b, ':');
    snprintf(r->tag, sizeof r->tag, "latest");
    if (colon && (!slash || colon > slash)) { *colon = 0; snprintf(r->tag, sizeof r->tag, "%s", colon + 1); }
    char *parts[4];
    int np = 0;
    for (char *t = strtok(b, "/"); t && np < 4; t = strtok(NULL, "/")) parts[np++] = t;
    if (np == 1) { snprintf(r->host, sizeof r->host, "registry.ollama.ai"); snprintf(r->ns, sizeof r->ns, "library"); snprintf(r->repo, sizeof r->repo, "%s", parts[0]); }
    else if (np == 2 && !strchr(parts[0], '.')) { snprintf(r->host, sizeof r->host, "registry.ollama.ai"); snprintf(r->ns, sizeof r->ns, "%s", parts[0]); snprintf(r->repo, sizeof r->repo, "%s", parts[1]); }
    else if (np == 3) { snprintf(r->host, sizeof r->host, "%s", parts[0]); snprintf(r->ns, sizeof r->ns, "%s", parts[1]); snprintf(r->repo, sizeof r->repo, "%s", parts[2]); }
    else return -1;
    if (!strcmp(r->host, "huggingface.co")) snprintf(r->host, sizeof r->host, "hf.co");
    if (!r->tag[0] || !r->repo[0] || r->repo[0] == '.' || r->ns[0] == '.' || r->tag[0] == '.') return -1;
    return 0;
}

static void ref_name(const mref *r, char *o, size_t n) {
    if (!strcmp(r->host, "registry.ollama.ai") && !strcmp(r->ns, "library")) snprintf(o, n, "%s:%s", r->repo, r->tag);
    else if (!strcmp(r->host, "registry.ollama.ai")) snprintf(o, n, "%s/%s:%s", r->ns, r->repo, r->tag);
    else snprintf(o, n, "%s/%s/%s:%s", r->host, r->ns, r->repo, r->tag);
}

// folder name in the store
static void name_slug(const char *name, char *o, size_t n) {
    size_t k = 0;
    for (const char *c = name; *c && k + 1 < n; c++) o[k++] = (*c == '/' || *c == ':') ? '-' : *c;
    o[k] = 0;
}

// ---------------------------------------------------------------- the model catalog

enum { SRC_STORE, SRC_FILE, SRC_OLLAMA };
typedef struct {
    char name[200], path[2048], mmproj[2048], arch[48];
    int src;
    double gb, exp_gb;
    dev_t dev;
    ino_t ino;
} mentry;

typedef struct { mentry *v; int n, cap; } mlist;

static int ml_has(const mlist *l, const char *path, dev_t *dv, ino_t *in) {
    struct stat st;
    if (stat(path, &st)) return 1;   // unreadable: treat as present (skip it)
    *dv = st.st_dev; *in = st.st_ino;
    for (int i = 0; i < l->n; i++)
        if (l->v[i].dev == st.st_dev && l->v[i].ino == st.st_ino) return 1;
    return 0;
}

static mentry *ml_add(mlist *l) {
    if (l->n == l->cap) l->v = realloc(l->v, sizeof(mentry) * (l->cap = l->cap ? l->cap * 2 : 32));
    mentry *e = &l->v[l->n++];
    memset(e, 0, sizeof *e);
    return e;
}

static void read_info(const char *dir, const char *key, char *o, size_t n) {
    char p[4096], line[1024];
    o[0] = 0;
    snprintf(p, sizeof p, "%s/info", dir);
    FILE *f = fopen(p, "r");
    if (!f) return;
    const size_t kl = strlen(key);
    while (fgets(line, sizeof line, f))
        if (!strncmp(line, key, kl) && line[kl] == '=') {
            line[strcspn(line, "\r\n")] = 0;
            snprintf(o, n, "%s", line + kl + 1);
        }
    fclose(f);
}

static void scan_store_in(mlist *l, const char *sd);
static void scan_store(mlist *l) {
    char sd[4096];
    store_dir(sd, sizeof sd);
    scan_store_in(l, sd);
    old_store_dir(sd, sizeof sd);
    scan_store_in(l, sd);
}
static void scan_store_in(mlist *l, const char *sd) {
    DIR *d = opendir(sd);
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d))) {
        if (de->d_name[0] == '.') continue;
        char dir[4096], mp[4200];
        snprintf(dir, sizeof dir, "%s/%s", sd, de->d_name);
        snprintf(mp, sizeof mp, "%s/model.gguf", dir);
        dev_t dv; ino_t in;
        if (!is_file(mp) || ml_has(l, mp, &dv, &in)) continue;
        mentry *e = ml_add(l);
        e->src = SRC_STORE; e->dev = dv; e->ino = in;
        snprintf(e->path, sizeof e->path, "%s", mp);
        read_info(dir, "name", e->name, sizeof e->name);
        if (!e->name[0]) snprintf(e->name, sizeof e->name, "%s", de->d_name);
        char mm[4200];
        snprintf(mm, sizeof mm, "%s/mmproj.gguf", dir);
        if (is_file(mm)) snprintf(e->mmproj, sizeof e->mmproj, "%s", mm);
        char ar[48], gb[32], ex[32];
        read_info(dir, "arch", ar, sizeof ar);
        read_info(dir, "gb", gb, sizeof gb);
        read_info(dir, "experts_gb", ex, sizeof ex);
        if (ar[0] && gb[0]) { snprintf(e->arch, sizeof e->arch, "%s", ar); e->gb = atof(gb); e->exp_gb = atof(ex); }
        else gguf_facts(mp, e->arch, sizeof e->arch, &e->gb, &e->exp_gb);
    }
    closedir(d);
}

// loose GGUF files: ~/models, ~/models/quarry (the installer's folder), the configured model's
// folder, and the folders in QUARRY_MODEL_DIRS (colon-separated; environment or quarry.env)
#define MAX_DIRS 24
static void add_dir(char dirs[][4096], int *nd, const char *d) {
    char p[4096];
    if (!d || !*d || *nd >= MAX_DIRS) return;
    if (d[0] == '~' && (d[1] == '/' || !d[1])) snprintf(p, sizeof p, "%s%s", home_dir(), d + 1);
    else snprintf(p, sizeof p, "%s", d);
    size_t l = strlen(p);
    while (l > 1 && p[l - 1] == '/') p[--l] = 0;
    for (int k = 0; k < *nd; k++) if (!strcmp(dirs[k], p)) return;
    snprintf(dirs[(*nd)++], 4096, "%s", p);
}
static void add_dir_list(char dirs[][4096], int *nd, const char *list) {
    char b[8192];
    if (!list) return;
    snprintf(b, sizeof b, "%s", list);
    for (char *t = strtok(b, ":"); t; t = strtok(NULL, ":")) add_dir(dirs, nd, t);
}
static void scan_files(mlist *l, int all) {
    static char dirs[MAX_DIRS][4096];
    int nd = 0;
    char tmp[4096];
    snprintf(tmp, sizeof tmp, "%s/models", home_dir()); add_dir(dirs, &nd, tmp);
    snprintf(tmp, sizeof tmp, "%s/models/quarry", home_dir()); add_dir(dirs, &nd, tmp);
    char cur[4096];
    if (conf_get("QUARRY_MODEL", cur, sizeof cur) && strrchr(cur, '/')) { *strrchr(cur, '/') = 0; add_dir(dirs, &nd, cur); }
    add_dir_list(dirs, &nd, getenv("QUARRY_MODEL_DIRS"));
    char list[8192];
    if (conf_get("QUARRY_MODEL_DIRS", list, sizeof list)) add_dir_list(dirs, &nd, list);
    // one level of subfolders too (a model downloaded into its own folder, e.g. ~/models/Qwen4-35B-A3B)
    for (int k = 0, top = nd; k < top; k++) {
        DIR *d = opendir(dirs[k]);
        if (!d) continue;
        struct dirent *de;
        while ((de = readdir(d))) {
            if (de->d_name[0] == '.') continue;
            char sp[4400]; struct stat sb;
            snprintf(sp, sizeof sp, "%s/%s", dirs[k], de->d_name);
            if (stat(sp, &sb) == 0 && S_ISDIR(sb.st_mode) && strlen(sp) < 4096) add_dir(dirs, &nd, sp);
        }
        closedir(d);
    }
    for (int k = 0; k < nd; k++) {
        DIR *d = opendir(dirs[k]);
        if (!d) continue;
        struct dirent *de;
        while ((de = readdir(d))) {
            const char *nm = de->d_name;
            size_t l2 = strlen(nm);
            if (nm[0] == '.' || l2 < 6 || strcmp(nm + l2 - 5, ".gguf") || strstr(nm, "mmproj")) continue;
            char p[4200];
            snprintf(p, sizeof p, "%s/%s", dirs[k], nm);
            dev_t dv; ino_t in;
            if (!is_file(p) || ml_has(l, p, &dv, &in)) continue;
            char arch[48];
            double gb = 0, ex = 0;
            if (!gguf_facts(p, arch, sizeof arch, &gb, &ex)) continue;
            if (!all && !quarry_arch_ok(arch)) continue;
            mentry *e = ml_add(l);
            e->src = SRC_FILE; e->dev = dv; e->ino = in; e->gb = gb; e->exp_gb = ex;
            snprintf(e->arch, sizeof e->arch, "%s", arch);
            snprintf(e->path, sizeof e->path, "%s", p);
            snprintf(e->name, sizeof e->name, "%.*s", (int)(l2 - 5), nm);
            quarry_find_mmproj(p, e->mmproj, sizeof e->mmproj);
        }
        closedir(d);
    }
}

// OLLAMA_MODELS as an ollama systemd service sets it (system or user unit), "" if not set
static void ollama_service_dir(int user, char *o, size_t n) {
    o[0] = 0;
    if (!have_cmd("systemctl")) return;
    char *av[] = {"systemctl", user ? "--user" : "--system", "show", "ollama.service", "-p", "Environment", "--value", NULL};
    char *out = run_capture(av, NULL);
    if (!out) return;
    char *p = strstr(out, "OLLAMA_MODELS=");
    if (p) {
        p += 14;
        size_t l = strcspn(p, " \n\"");
        snprintf(o, n, "%.*s", (int)l, p);
    }
    free(out);
}

// where a local Ollama keeps its models (manifests/ and blobs/ under each root)
static int ollama_roots(char roots[][1024], int max) {
    char cand[8][1024];
    int nc = 0;
    const char *env = getenv("OLLAMA_MODELS");
    if (env && *env) snprintf(cand[nc++], 1024, "%s", env);
    ollama_service_dir(0, cand[nc], 1024); if (cand[nc][0]) nc++;   // e.g. Arch: /var/lib/ollama
    ollama_service_dir(1, cand[nc], 1024); if (cand[nc][0]) nc++;
    snprintf(cand[nc++], 1024, "%s/.ollama/models", home_dir());
    snprintf(cand[nc++], 1024, "/var/lib/ollama");
    snprintf(cand[nc++], 1024, "/var/lib/ollama/.ollama/models");
    snprintf(cand[nc++], 1024, "/usr/share/ollama/.ollama/models");
    int n = 0;
    for (int i = 0; i < nc && n < max; i++) {   // existing ones, each once
        char rp[PATH_MAX], md[1100];
        snprintf(md, sizeof md, "%s/manifests", cand[i]);
        if (!realpath(cand[i], rp) || access(md, R_OK)) continue;
        int dup = 0;
        for (int k = 0; k < n; k++) if (!strcmp(roots[k], rp)) dup = 1;
        if (!dup) snprintf(roots[n++], 1024, "%s", rp);
    }
    return n;
}

typedef struct { char type[96], digest[80]; long long size; } mlayer;

static int digest_ok(const char *d) {
    if (strncmp(d, "sha256:", 7) || strlen(d) != 71) return 0;
    for (const char *c = d + 7; *c; c++)
        if (!isxdigit((unsigned char)*c)) return 0;
    return 1;
}

// layers of an Ollama manifest (and its config blob)
static int parse_manifest(const char *js, mlayer *L, int max, mlayer *cfg) {
    const char *end = js + strlen(js);
    const char *c = strstr(js, "\"config\"");
    if (cfg) memset(cfg, 0, sizeof *cfg);
    if (c && cfg) {
        const char *o = strchr(c, '{'), *x = o ? strchr(o, '}') : NULL;
        if (x) {
            char sz[32] = "0";
            jget(o, x, "mediaType", cfg->type, sizeof cfg->type);
            jget(o, x, "digest", cfg->digest, sizeof cfg->digest);
            jget(o, x, "size", sz, sizeof sz);
            cfg->size = atoll(sz);
        }
    }
    const char *p = strstr(js, "\"layers\"");
    if (!p || !(p = strchr(p, '['))) return 0;
    int n = 0;
    while (n < max) {
        const char *o = strchr(p, '{'), *rb = strchr(p, ']');
        if (!o || (rb && rb < o)) break;
        const char *x = strchr(o, '}');
        if (!x || x > end) break;
        char sz[32] = "0";
        memset(&L[n], 0, sizeof L[n]);
        jget(o, x, "mediaType", L[n].type, sizeof L[n].type);
        jget(o, x, "digest", L[n].digest, sizeof L[n].digest);
        jget(o, x, "size", sz, sizeof sz);
        L[n].size = atoll(sz);
        if (digest_ok(L[n].digest)) n++;
        p = x + 1;
    }
    return n;
}

static char *read_small(const char *path, size_t max) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char *b = malloc(max + 1);
    size_t n = fread(b, 1, max, f);
    fclose(f);
    b[n] = 0;
    return b;
}

static void blob_path(const char *root, const char *digest, char *o, size_t n) {
    snprintf(o, n, "%s/blobs/sha256-%s", root, digest + 7);
}

// models of a local Ollama that Quarry can run (all: every GGUF model)
static void scan_ollama(mlist *l, int all) {
    char roots[8][1024];
    const int nr = ollama_roots(roots, 8);
    for (int r = 0; r < nr; r++) {
        char md[1100];
        snprintf(md, sizeof md, "%s/manifests", roots[r]);
        DIR *d1 = opendir(md);
        if (!d1) continue;
        struct dirent *h;
        while ((h = readdir(d1))) {   // host / namespace / repo / tag
            if (h->d_name[0] == '.') continue;
            char p1[1400];
            snprintf(p1, sizeof p1, "%s/%s", md, h->d_name);
            DIR *d2 = opendir(p1);
            if (!d2) continue;
            struct dirent *ns;
            while ((ns = readdir(d2))) {
                if (ns->d_name[0] == '.') continue;
                char p2[1700];
                snprintf(p2, sizeof p2, "%s/%s", p1, ns->d_name);
                DIR *d3 = opendir(p2);
                if (!d3) continue;
                struct dirent *rp;
                while ((rp = readdir(d3))) {
                    if (rp->d_name[0] == '.') continue;
                    char p3[2000];
                    snprintf(p3, sizeof p3, "%s/%s", p2, rp->d_name);
                    DIR *d4 = opendir(p3);
                    if (!d4) continue;
                    struct dirent *tg;
                    while ((tg = readdir(d4))) {
                        if (tg->d_name[0] == '.') continue;
                        char mf[2300];
                        snprintf(mf, sizeof mf, "%s/%s", p3, tg->d_name);
                        if (!is_file(mf)) continue;
                        char *js = read_small(mf, 1 << 16);
                        if (!js) continue;
                        mlayer L[16];
                        const int nl = parse_manifest(js, L, 16, NULL);
                        free(js);
                        char model[1200] = "", proj[1200] = "";
                        for (int i = 0; i < nl; i++) {
                            if (!strcmp(L[i].type, "application/vnd.ollama.image.model")) blob_path(roots[r], L[i].digest, model, sizeof model);
                            else if (!strcmp(L[i].type, "application/vnd.ollama.image.projector")) blob_path(roots[r], L[i].digest, proj, sizeof proj);
                        }
                        dev_t dv; ino_t in;
                        if (!model[0] || !is_file(model) || ml_has(l, model, &dv, &in)) continue;
                        char arch[48];
                        double gb = 0, ex = 0;
                        if (!gguf_facts(model, arch, sizeof arch, &gb, &ex)) continue;
                        if (!all && !quarry_arch_ok(arch)) continue;
                        mref rf;
                        snprintf(rf.host, sizeof rf.host, "%s", h->d_name);
                        snprintf(rf.ns, sizeof rf.ns, "%s", ns->d_name);
                        snprintf(rf.repo, sizeof rf.repo, "%s", rp->d_name);
                        snprintf(rf.tag, sizeof rf.tag, "%s", tg->d_name);
                        mentry *e = ml_add(l);
                        e->src = SRC_OLLAMA; e->dev = dv; e->ino = in; e->gb = gb; e->exp_gb = ex;
                        ref_name(&rf, e->name, sizeof e->name);
                        snprintf(e->arch, sizeof e->arch, "%s", arch);
                        snprintf(e->path, sizeof e->path, "%s", model);
                        if (proj[0] && is_file(proj)) snprintf(e->mmproj, sizeof e->mmproj, "%s", proj);
                    }
                    closedir(d4);
                }
                closedir(d3);
            }
            closedir(d2);
        }
        closedir(d1);
    }
}

static void catalog(mlist *l, int all) {
    scan_store(l);
    scan_files(l, all);
    scan_ollama(l, all);
}

// ---------------------------------------------------------------- vision projectors

static int64_t model_embd(const char *path) {
    qg_file g;
    char magic[4] = {0};
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    const int ok = read(fd, magic, 4) == 4 && !memcmp(magic, "GGUF", 4);
    close(fd);
    if (!ok || qg_open(&g, path)) return -1;
    const char *a = qg_get_str(&g, "general.architecture");
    char k[128];
    int64_t v = -1;
    if (a && strcmp(a, "clip")) { snprintf(k, sizeof k, "%s.embedding_length", a); v = qg_get_int(&g, k, -1); }
    else v = qg_get_int(&g, "clip.vision.projection_dim", -1);
    qg_close(&g);
    return v;
}

// a word of a projector's name that says nothing about which model it is for
static int weak_word(const char *w) {
    if (!*w || !strcmp(w, "mmproj") || !strcmp(w, "model") || !strcmp(w, "vision") || !strcmp(w, "gguf")) return 1;
    if (!strcmp(w, "f16") || !strcmp(w, "f32") || !strcmp(w, "bf16") || !strcmp(w, "fp16") || !strcmp(w, "fp32")) return 1;
    if ((w[0] == 'q' || (w[0] == 'i' && w[1] == 'q')) && isdigit((unsigned char)w[w[0] == 'q' ? 1 : 2])) return 1;   // q8, iq4, ...
    for (const char *c = w; *c; c++) if (!isdigit((unsigned char)*c)) return 0;
    return 1;   // a bare number
}

// how well a projector's name fits a model's name: matched words, or -1 if one does not fit
static int name_fit(const char *proj_base, const char *model_base) {
    char p[512], m[512];
    snprintf(p, sizeof p, "%s", proj_base);
    snprintf(m, sizeof m, "%s", model_base);
    for (char *c = p; *c; c++) *c = tolower((unsigned char)*c);
    for (char *c = m; *c; c++) *c = tolower((unsigned char)*c);
    char *dot = strstr(p, ".gguf");
    if (dot) *dot = 0;
    int words = 0;
    for (char *w = strtok(p, "-_ "); w; w = strtok(NULL, "-_ ")) {
        if (weak_word(w)) continue;
        if (!strstr(m, w)) return -1;
        words++;
    }
    return words;
}

int quarry_find_mmproj(const char *model, char *out, size_t n) {
    out[0] = 0;
    char dir[4096];
    snprintf(dir, sizeof dir, "%s", model);
    char *sl = strrchr(dir, '/');
    const char *base = sl ? sl + 1 : model;
    if (sl) *sl = 0; else snprintf(dir, sizeof dir, ".");
    char own[4200];   // a store folder holds one model: its projector is simply mmproj.gguf
    snprintf(own, sizeof own, "%s/mmproj.gguf", dir);
    if (!strcmp(base, "model.gguf") && is_file(own)) { snprintf(out, n, "%s", own); return 0; }
    DIR *d = opendir(dir);
    if (!d) return -1;
    const int64_t embd = model_embd(model);
    int best = 0;
    struct dirent *de;
    while ((de = readdir(d))) {
        char low[512];
        snprintf(low, sizeof low, "%s", de->d_name);
        for (char *c = low; *c; c++) *c = tolower((unsigned char)*c);
        const size_t l = strlen(low);
        if (!strstr(low, "mmproj") || l < 6 || strcmp(low + l - 5, ".gguf")) continue;
        const int fit = name_fit(de->d_name, base);
        if (fit <= best) continue;   // needs at least one word in common, and every word to fit
        char p[4400];
        snprintf(p, sizeof p, "%s/%s", dir, de->d_name);
        const int64_t pd = model_embd(p);
        if (embd > 0 && pd > 0 && pd != embd) continue;   // made for a model of another width
        best = fit;
        snprintf(out, n, "%s", p);
    }
    closedir(d);
    return out[0] ? 0 : -1;
}

// ---------------------------------------------------------------- the store

// link (hard if possible: survives `ollama rm`, costs no space) or copy-free symlink
static int link_in(const char *src, const char *dst) {
    unlink(dst);
    if (!link(src, dst)) return 0;
    return symlink(src, dst);
}

static int write_info(const char *dir, const char *name, const char *arch, double gb, double ex, const char *source) {
    char p[4096];
    snprintf(p, sizeof p, "%s/info", dir);
    FILE *f = fopen(p, "w");
    if (!f) return -1;
    fprintf(f, "name=%s\narch=%s\ngb=%.2f\nexperts_gb=%.2f\nsource=%s\n", name, arch, gb, ex, source);
    return fclose(f);
}

// put a model (and its projector) into the store under name; out gets the stored path
static int store_put(const char *name, const char *model, const char *mm, const char *source, char *out, size_t on) {
    char sd[4096], slug[256], dir[4400], dst[4500];
    store_dir(sd, sizeof sd);
    name_slug(name, slug, sizeof slug);
    snprintf(dir, sizeof dir, "%s/%s", sd, slug);
    if (mkdirs(dir)) { fprintf(stderr, "quarry: cannot create %s: %s\n", dir, strerror(errno)); return -1; }
    snprintf(dst, sizeof dst, "%s/model.gguf", dir);
    if (link_in(model, dst)) { fprintf(stderr, "quarry: cannot link %s: %s\n", model, strerror(errno)); return -1; }
    char mmd[4500];
    snprintf(mmd, sizeof mmd, "%s/mmproj.gguf", dir);
    if (mm && *mm) link_in(mm, mmd);
    char arch[48] = "?";
    double gb = 0, ex = 0;
    gguf_facts(dst, arch, sizeof arch, &gb, &ex);
    write_info(dir, name, arch, gb, ex, source);
    if (out) snprintf(out, on, "%s", dst);
    return 0;
}

static int find_entry(const mlist *l, const char *name) {
    char withtag[256];
    snprintf(withtag, sizeof withtag, "%s:latest", name);
    for (int pass = 0; pass < 2; pass++)   // the store first, then the rest
        for (int i = 0; i < l->n; i++) {
            if ((l->v[i].src == SRC_STORE) != (pass == 0)) continue;
            if (!strcmp(l->v[i].name, name) || !strcmp(l->v[i].name, withtag)) return i;
        }
    int hit = -1;   // a unique start of a name: "qwen3.6" for "qwen3.6:35b-a3b"
    for (int i = 0; i < l->n; i++)
        if (!strncmp(l->v[i].name, name, strlen(name))) {
            if (hit >= 0 && strcmp(l->v[hit].name, l->v[i].name)) return -1;
            if (hit < 0) hit = i;
        }
    return hit;
}

static void sha256_of(const char *path, char *o, size_t n) {
    char *av[] = {"sha256sum", (char *)path, NULL};
    char *out = run_capture(av, NULL);
    o[0] = 0;
    if (out) { snprintf(o, n, "%.64s", out); free(out); }
}

static double free_gb(const char *dir) {
    struct statvfs s;
    return statvfs(dir, &s) ? -1 : (double)s.f_bavail * s.f_frsize / 1e9;
}

// a blob of the registry into dst (resumes a .part file), checked against its digest
static int fetch_blob(const mref *r, const mlayer *L, const char *dst, const char *what) {
    char url[1024], part[4200];
    snprintf(url, sizeof url, "https://%s/v2/%s/%s/blobs/%s", r->host, r->ns, r->repo, L->digest);
    snprintf(part, sizeof part, "%s.part", dst);
    printf("  downloading %s (%.2f GB)\n", what, L->size / 1e9);
    char *av[] = {"curl", "-fL", "-C", "-", "--retry", "3", "--progress-bar", "-o", part, url, NULL};
    int rc = run_argv(av, 0);
    if (rc == 33) {   // the server would not resume: start over
        unlink(part);
        rc = run_argv(av, 0);
    }
    if (rc) { fprintf(stderr, R_ "  download failed (curl exit %d); run the pull again to resume" N_ "\n", rc); return -1; }
    printf("  checking…\r");
    fflush(stdout);
    char sum[80];
    sha256_of(part, sum, sizeof sum);
    if (strcmp(sum, L->digest + 7)) {
        fprintf(stderr, R_ "  %s is damaged (checksum differs); removed it, pull again" N_ "\n", what);
        unlink(part);
        return -1;
    }
    return rename(part, dst);
}

// an Ollama blob already on this machine (same digest and size)
static int local_blob(const mlayer *L, char *o, size_t n) {
    char roots[8][1024];
    const int nr = ollama_roots(roots, 8);
    for (int r = 0; r < nr; r++) {
        blob_path(roots[r], L->digest, o, n);
        struct stat st;
        if (!stat(o, &st) && st.st_size == L->size && !access(o, R_OK)) return 1;
    }
    return 0;
}

int quarry_pull(const char *refstr, char *out, size_t on) {
    mref r;
    if (parse_ref(refstr, &r)) {
        fprintf(stderr, "quarry: '%s' is not a model name (like qwen3.6:35b-a3b, user/model:tag or hf.co/user/repo:Q4_K_M)\n", refstr ? refstr : "");
        return 1;
    }
    char name[256], url[1024];
    ref_name(&r, name, sizeof name);
    snprintf(url, sizeof url, "https://%s/v2/%s/%s/manifests/%s", r.host, r.ns, r.repo, r.tag);
    printf(B_ "pulling %s" N_ "\n", name);
    char *av[] = {"curl", "-fsSL", "--retry", "2", "-H", "Accept: application/vnd.docker.distribution.manifest.v2+json", url, NULL};
    char *js = run_capture(av, NULL);
    if (!js) {
        fprintf(stderr, R_ "  not found: %s (check the name on ollama.com/library or huggingface.co; or no internet)" N_ "\n", name);
        return 1;
    }
    mlayer L[16], cfg;
    const int nl = parse_manifest(js, L, 16, &cfg);
    free(js);
    const mlayer *model = NULL, *proj = NULL;
    for (int i = 0; i < nl; i++) {
        if (!strcmp(L[i].type, "application/vnd.ollama.image.model")) model = &L[i];
        else if (!strcmp(L[i].type, "application/vnd.ollama.image.projector")) proj = &L[i];
    }
    if (!model) { fprintf(stderr, R_ "  %s has no model file" N_ "\n", name); return 1; }
    // the architecture, from the small config blob, before downloading gigabytes
    char archs[200];
    arch_list(archs, sizeof archs);
    if (digest_ok(cfg.digest)) {
        char curl_cfg[1024];
        snprintf(curl_cfg, sizeof curl_cfg, "https://%s/v2/%s/%s/blobs/%s", r.host, r.ns, r.repo, cfg.digest);
        char *cv[] = {"curl", "-fsSL", curl_cfg, NULL};
        char *cj = run_capture(cv, NULL);
        char fam[64] = "";
        if (cj) { jget(cj, cj + strlen(cj), "model_family", fam, sizeof fam); free(cj); }
        if (fam[0] && !quarry_arch_ok(fam)) {
            fprintf(stderr, R_ "  %s is a '%s' model: Quarry runs %s" N_ "\n", name, fam, archs);
            return 1;
        }
        if (fam[0]) printf("  architecture: %s\n", fam);
    }
    char sd[4096], slug[256], dir[4400], dst[4500], mmd[4500];
    store_dir(sd, sizeof sd);
    name_slug(name, slug, sizeof slug);
    snprintf(dir, sizeof dir, "%s/%s", sd, slug);
    if (mkdirs(dir)) { fprintf(stderr, "quarry: cannot create %s: %s\n", dir, strerror(errno)); return 1; }
    snprintf(dst, sizeof dst, "%s/model.gguf", dir);
    snprintf(mmd, sizeof mmd, "%s/mmproj.gguf", dir);
    const mlayer *want[2] = {model, proj};
    const char *dsts[2] = {dst, mmd}, *what[2] = {"model", "vision encoder"};
    for (int k = 0; k < 2; k++) {
        if (!want[k]) continue;
        struct stat st;
        if (!stat(dsts[k], &st) && st.st_size == want[k]->size) { printf("  %s: already here\n", what[k]); continue; }
        char lb[1200];
        if (local_blob(want[k], lb, sizeof lb) && !link_in(lb, dsts[k])) { printf("  %s: taken from your Ollama (no download)\n", what[k]); continue; }
        double fr = free_gb(dir);
        if (fr >= 0 && fr < want[k]->size / 1e9 + 0.5) {
            fprintf(stderr, R_ "  not enough disk space: %.1f GB free in %s, %.1f GB needed" N_ "\n", fr, dir, want[k]->size / 1e9 + 0.5);
            return 1;
        }
        if (fetch_blob(&r, want[k], dsts[k], what[k])) return 1;
    }
    char arch[48] = "?";
    double gb = 0, ex = 0;
    gguf_facts(dst, arch, sizeof arch, &gb, &ex);
    write_info(dir, name, arch, gb, ex, "pull");
    if (!quarry_arch_ok(arch)) printf(R_ "  saved, but its architecture '%s' is not one Quarry runs (%s)" N_ "\n", arch, archs);
    else printf(G_ "  ✓ saved %s" N_ " (%.1f GB, %s%s)\n", name, gb, arch, proj ? ", vision" : "");
    if (out) snprintf(out, on, "%s", dst);
    return 0;
}

static const char *src_label(int s) { return s == SRC_STORE ? "quarry" : s == SRC_FILE ? "file" : "ollama"; }

int quarry_list(int all) {
    mlist l = {0};
    catalog(&l, all);
    if (!l.n) {
        printf("no models yet. Get one: quarry pull qwen3.6:35b-a3b   (or plain 'quarry' for the menu)\n");
        return 0;
    }
    printf(B_ "%-44s %-14s %8s  %-7s %s" N_ "\n", "NAME", "ARCH", "SIZE", "FROM", "");
    for (int i = 0; i < l.n; i++) {
        const mentry *e = &l.v[i];
        printf("%-44s %-14s %6.1f GB  %-7s %s%s\n", e->name, e->arch, e->gb, src_label(e->src),
               e->mmproj[0] ? "vision " : "", quarry_arch_ok(e->arch) ? "" : D_ "(not supported)" N_);
    }
    free(l.v);
    return 0;
}

int quarry_rm(const char *name) {
    mlist l = {0};
    scan_store(&l);
    int i = name ? find_entry(&l, name) : -1;
    if (i < 0) { fprintf(stderr, "quarry: no model '%s' in the store (quarry list)\n", name ? name : ""); free(l.v); return 1; }
    {   // a name matched by its start ("qwen" for "qwen3.6:35b") is confirmed first
        char withtag[256];
        snprintf(withtag, sizeof withtag, "%s:latest", name);
        if (strcmp(l.v[i].name, name) && strcmp(l.v[i].name, withtag)) {
            if (!isatty(0)) { fprintf(stderr, "quarry: '%s' matches %s; give the full name to remove it\n", name, l.v[i].name); free(l.v); return 1; }
            printf("remove %s? [y/N] ", l.v[i].name);
            fflush(stdout);
            char ans[16] = "";
            if (!fgets(ans, sizeof ans, stdin) || (ans[0] != 'y' && ans[0] != 'Y')) { printf("kept\n"); free(l.v); return 1; }
        }
    }
    char dir[4096], p[4200];
    snprintf(dir, sizeof dir, "%s", l.v[i].path);
    *strrchr(dir, '/') = 0;
    const char *files[] = {"model.gguf", "mmproj.gguf", "info", "model.gguf.part", "mmproj.gguf.part"};
    for (int k = 0; k < 5; k++) { snprintf(p, sizeof p, "%s/%s", dir, files[k]); unlink(p); }
    rmdir(dir);
    printf("removed %s\n", l.v[i].name);
    free(l.v);
    return 0;
}

int quarry_resolve(const char *arg, char *path, size_t n, char *mm, size_t mn) {
    mm[0] = 0;
    if (is_file(arg)) { snprintf(path, n, "%s", arg); return 0; }
    if (strchr(arg, '/') && (arg[0] == '/' || arg[0] == '.' || arg[0] == '~' || strstr(arg, ".gguf"))) {
        fprintf(stderr, "quarry: model file not found: %s\n", arg);
        return 1;
    }
    mlist l = {0};
    catalog(&l, 0);
    int i = find_entry(&l, arg);
    if (i >= 0 && l.v[i].src == SRC_OLLAMA) {   // used by name: save it like the others
        mentry e = l.v[i];
        if (!store_put(e.name, e.path, e.mmproj, "ollama", path, n)) {
            char sd[4096];
            snprintf(sd, sizeof sd, "%s", path);
            *strrchr(sd, '/') = 0;
            snprintf(mm, mn, "%s", e.mmproj[0] ? strcat(sd, "/mmproj.gguf") : "");
            free(l.v);
            return 0;
        }
    }
    if (i >= 0) {
        snprintf(path, n, "%s", l.v[i].path);
        snprintf(mm, mn, "%s", l.v[i].mmproj);
        free(l.v);
        return 0;
    }
    free(l.v);
    mref r;
    if (parse_ref(arg, &r)) { fprintf(stderr, "quarry: no model '%s' (quarry list shows them)\n", arg); return 1; }
    if (quarry_pull(arg, path, n)) return 1;   // like `ollama run`: not here yet, so get it
    char d[4096];
    snprintf(d, sizeof d, "%s", path);
    *strrchr(d, '/') = 0;
    strncat(d, "/mmproj.gguf", sizeof d - strlen(d) - 1);
    if (is_file(d)) snprintf(mm, mn, "%s", d);
    return 0;
}

// ---------------------------------------------------------------- the server

// GET a path from the local server: 1 answered (body in buf), 0 busy (no answer in time),
// -1 not running
static int http_get(int port, const char *path, char *buf, size_t cap, int ms) {
    buf[0] = 0;
    int s = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
    if (s < 0) return -1;
    struct sockaddr_in a = {0};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(s, (struct sockaddr *)&a, sizeof a) && errno != EINPROGRESS) { close(s); return -1; }
    struct pollfd p = {s, POLLOUT, 0};
    if (poll(&p, 1, ms) <= 0) { close(s); return 0; }
    int err = 0;
    socklen_t el = sizeof err;
    getsockopt(s, SOL_SOCKET, SO_ERROR, &err, &el);
    if (err) { close(s); return -1; }
    char req[512];
    int rl = snprintf(req, sizeof req, "GET %s HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", path);
    if (send(s, req, rl, MSG_NOSIGNAL) != rl) { close(s); return 0; }
    size_t n = 0;
    p.events = POLLIN;
    while (n + 1 < cap) {
        if (poll(&p, 1, ms) <= 0) break;
        ssize_t r = recv(s, buf + n, cap - n - 1, 0);
        if (r <= 0) break;
        n += r;
    }
    close(s);
    buf[n] = 0;
    char *body = strstr(buf, "\r\n\r\n");
    if (!body) return 0;
    memmove(buf, body + 4, strlen(body + 4) + 1);
    return 1;
}

typedef struct { int state; char model[256]; int vision; double idle; } srv_t;   // state: 0 stopped, 1 ready, 2 busy

static srv_t server_status_on(int port) {
    srv_t s = {0};
    char b[4096], v[64];
    int r = http_get(port, "/v1/stats", b, sizeof b, 400);
    if (r < 0) return s;
    if (r == 0 || !strchr(b, '{')) { s.state = 2; return s; }
    s.state = 1;
    jget(b, b + strlen(b), "model", s.model, sizeof s.model);
    if (jget(b, b + strlen(b), "vision", v, sizeof v)) s.vision = !strcmp(v, "true");
    if (jget(b, b + strlen(b), "idle_s", v, sizeof v)) s.idle = atof(v);
    return s;
}
static srv_t server_status(void) { return server_status_on(conf_port()); }

static int have_systemd(void) {
    char *av[] = {"systemctl", "--user", "show-environment", NULL};
    return have_cmd("systemctl") && run_argv(av, 1) == 0;
}

static void service_install(void) {
    char up[4096], exe[4096], cp[4096];
    unit_path(up, sizeof up);
    if (is_file(up)) return;
    self_exe(exe, sizeof exe);
    conf_path(cp, sizeof cp);
    char dir[4096];
    snprintf(dir, sizeof dir, "%s", up);
    *strrchr(dir, '/') = 0;
    mkdirs(dir);
    FILE *f = fopen(up, "w");
    if (!f) return;
    fprintf(f, "[Unit]\nDescription=Quarry local LLM server\nAfter=network.target\n\n[Service]\nEnvironmentFile=%s\n"
               "ExecStart=%s serve -m ${QUARRY_MODEL} --host 127.0.0.1 --port ${QUARRY_PORT} -c ${QUARRY_CTX}\n"
               "Restart=on-failure\nRestartSec=5\n\n[Install]\nWantedBy=default.target\n", cp, exe);
    fclose(f);
    char *av[] = {"systemctl", "--user", "daemon-reload", NULL};
    run_argv(av, 1);
}

static void conf_defaults(void) {
    char v[64];
    if (!conf_get("QUARRY_PORT", v, sizeof v)) conf_set("QUARRY_PORT", "8090");
    if (!conf_get("QUARRY_CTX", v, sizeof v)) conf_set("QUARRY_CTX", "16384");
}

static void pid_path(char *o, size_t n) { char d[4000]; state_dir(d, sizeof d); snprintf(o, n, "%s/serve.pid", d); }

// start, stop or restart the server: the systemd user service, or a background process
static int server_ctl(const char *what) {
    conf_defaults();
    if (have_systemd()) {
        service_install();
        char *av[] = {"systemctl", "--user", (char *)what, "quarry.service", NULL};
        return run_argv(av, 1);
    }
    char pp[4096], line[64];
    pid_path(pp, sizeof pp);
    if (strcmp(what, "start")) {   // stop / restart
        FILE *f = fopen(pp, "r");
        pid_t old = f && fgets(line, sizeof line, f) ? atoi(line) : 0;
        if (f) fclose(f);
        // only our own server (the pid may have been reused since), and wait until it is gone: a
        // big model takes a while to unmap, and the new one could not bind the port meanwhile
        if (old > 1) {
            char pe[64], tgt[4096], me[4096];
            snprintf(pe, sizeof pe, "/proc/%d/exe", (int)old);
            const ssize_t tl = readlink(pe, tgt, sizeof tgt - 1);
            self_exe(me, sizeof me);
            if (tl > 0) {
                tgt[tl] = 0;
                if (!strcmp(tgt, me) || strstr(tgt, "quarry")) {
                    kill(old, SIGTERM);
                    for (int i = 0; i < 200 && !kill(old, 0); i++) usleep(50000);   // up to 10 s
                }
            }
        }
        unlink(pp);
        if (!strcmp(what, "stop")) return 0;
    }
    char exe[4096], model[4096], port[16], ctx[16], log[4096];
    self_exe(exe, sizeof exe);
    if (!conf_get("QUARRY_MODEL", model, sizeof model)) return -1;
    snprintf(port, sizeof port, "%d", conf_port());
    if (!conf_get("QUARRY_CTX", ctx, sizeof ctx)) snprintf(ctx, sizeof ctx, "16384");
    char d[4000];
    state_dir(d, sizeof d);
    mkdirs(d);
    snprintf(log, sizeof log, "%s/serve.log", d);
    pid_t p = fork();
    if (p < 0) return -1;
    if (!p) {
        setsid();
        int fd = open(log, O_WRONLY | O_CREAT | O_APPEND, 0644), nul = open("/dev/null", O_RDONLY);
        if (fd >= 0) { dup2(fd, 1); dup2(fd, 2); }
        if (nul >= 0) dup2(nul, 0);
        // nothing else of the caller's (e.g. the installer's lock on fd 9) lives on in the server
        for (int k = 3; k < 1024; k++) close(k);
        // every KEY=VALUE of quarry.env, as systemd's EnvironmentFile= would (PREFIX_DIR,
        // MODEL_DIRS, tuning flags ...), not only a few
        const char *keys[] = {"QUARRY_CACHE_GB", "QUARRY_MMPROJ", "QUARRY_GPU_GB", NULL};
        for (int i = 0; keys[i]; i++) unsetenv(keys[i]);
        char cp[4096], line[4096];
        conf_path(cp, sizeof cp);
        FILE *cf = fopen(cp, "r");
        while (cf && fgets(line, sizeof line, cf)) {
            line[strcspn(line, "\r\n")] = 0;
            char *eq = strchr(line, '=');
            if (line[0] == '#' || !eq || eq == line) continue;
            *eq = 0;
            char *v = eq + 1;
            size_t vl = strlen(v);
            if (vl >= 2 && (v[0] == '"' || v[0] == '\'') && v[vl - 1] == v[0]) { v[vl - 1] = 0; v++; }
            setenv(line, v, 1);
        }
        if (cf) fclose(cf);
        char *av[] = {exe, "serve", "-m", model, "--host", "127.0.0.1", "--port", port, "-c", ctx, NULL};
        execv(exe, av);
        _exit(127);
    }
    FILE *f = fopen(pp, "w");
    if (f) { fprintf(f, "%d\n", (int)p); fclose(f); }
    return 0;
}

// the server is not running and not starting: failed, stopped, or (without systemd) its process
// is gone. wait_ready stops waiting then, instead of spinning for 15 minutes.
static int server_failed(void) {
    if (!have_systemd()) {
        char pp[4096], line[64];
        pid_path(pp, sizeof pp);
        FILE *f = fopen(pp, "r");
        int pid = f && fgets(line, sizeof line, f) ? atoi(line) : 0;
        if (f) fclose(f);
        return pid > 1 && kill(pid, 0) != 0 && errno == ESRCH;
    }
    char *av[] = {"systemctl", "--user", "is-active", "quarry.service", NULL};
    char *out = run_capture(av, NULL);
    int failed = out && !strncmp(out, "failed", 6);
    int down = out && (!strncmp(out, "inactive", 8) || failed);
    free(out);
    return down;
}

// wait until the server answers (the model takes a while to load)
static int wait_ready(void) {
    const char *spin = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏";
    time_t t0 = time(NULL);
    for (int i = 0;; i++) {
        srv_t s = server_status();
        if (s.state == 1) { printf("\r\x1b[K"); return 0; }
        if (server_failed() || time(NULL) - t0 > 900) break;
        printf("\r  %.3s loading the model… %lds\x1b[K", spin + (i % 10) * 3, (long)(time(NULL) - t0));
        fflush(stdout);
        usleep(250000);
    }
    printf("\r\x1b[K" R_ "  the server did not start." N_ "\n");
    if (have_systemd()) {
        char *av[] = {"journalctl", "--user", "-u", "quarry.service", "-n", "15", "--no-pager", "-o", "cat", NULL};
        run_argv(av, 0);
    } else {
        printf("  log: ~/.local/state/quarry/serve.log\n");
    }
    return -1;
}

// ---------------------------------------------------------------- terminal UI

static struct termios g_tio;
static int g_raw;

static void raw_off(void) {
    if (!g_raw) return;
    tcsetattr(0, TCSANOW, &g_tio);
    g_raw = 0;
    printf("\x1b[?25h");
    fflush(stdout);
}

static void raw_on(void) {
    if (g_raw) return;
    tcgetattr(0, &g_tio);
    struct termios t = g_tio;
    t.c_lflag &= ~(ICANON | ECHO);
    t.c_cc[VMIN] = 1;
    t.c_cc[VTIME] = 0;
    tcsetattr(0, TCSANOW, &t);
    g_raw = 1;
    printf("\x1b[?25l");
    fflush(stdout);
}

static void on_signal(int sig) {
    raw_off();
    signal(sig, SIG_DFL);
    raise(sig);
}

enum { K_UP = 1000, K_DOWN, K_ESC = 27, K_ENTER = 10 };

static int read_key(void) {
    unsigned char c;
    if (read(0, &c, 1) != 1) return -1;
    if (c == 13) return K_ENTER;
    if (c != 27) return c;
    struct pollfd p = {0, POLLIN, 0};
    if (poll(&p, 1, 40) <= 0) return K_ESC;
    unsigned char s[8];
    if (read(0, s, 1) != 1) return K_ESC;
    if (s[0] != '[' && s[0] != 'O') return K_ESC;
    if (read(0, s + 1, 1) != 1) return K_ESC;
    if (s[1] == 'A') return K_UP;
    if (s[1] == 'B') return K_DOWN;
    while (s[1] >= '0' && s[1] <= '9' && read(0, s + 1, 1) == 1) {}   // other keys: skip the rest
    return 0;
}

// a list to pick from with the arrow keys: the index, -1 for back, or -2 - index for 'd'
// (delete) when del is set
static int pick(const char *title, const char *sub, int n, char **lab, char **hint, int sel, int del) {
    raw_on();
    int top = 0, lines = 0;
    const int rows = term_rows() - 8 > 4 ? term_rows() - 8 : 4, cols = term_cols();
    if (sel < 0 || sel >= n) sel = 0;
    for (;;) {
        if (lines) printf("\x1b[%dF\x1b[J", lines);
        lines = 0;
        printf("%s\n", title); lines++;
        if (sub && *sub) {   // a description can span several lines: count them all, or the redraw drifts
            printf(D_ "%s" N_ "\n", sub);
            lines++;
            for (const char *c = sub; *c; c++) lines += *c == '\n';
        }
        printf("\n"); lines++;
        if (sel < top) top = sel;
        if (sel >= top + rows) top = sel - rows + 1;
        for (int i = top; i < n && i < top + rows; i++) {
            const int room = cols - 8 - (int)strlen(lab[i]);
            if (i == sel) printf("  " A_ B_ "❯ %.*s" N_, cols - 8, lab[i]);
            else printf("    %.*s", cols - 8, lab[i]);
            if (hint && hint[i] && *hint[i] && room > 6) printf("  " D_ "%.*s" N_, room - 4, hint[i]);
            printf("\x1b[K\n");
            lines++;
        }
        if (n > rows) { printf(D_ "    (%d more)" N_ "\n", n - rows); lines++; }
        printf("\n" D_ "↑/↓ move · enter select%s · esc back" N_ "\n", del ? " · d remove" : "");
        lines += 2;
        fflush(stdout);
        const int k = read_key();
        if (k == K_UP || k == 'k') sel = (sel + n - 1) % n;
        else if (k == K_DOWN || k == 'j') sel = (sel + 1) % n;
        else if (k >= '1' && k <= '9' && k - '1' < n) sel = k - '1';
        else if (k == K_ENTER || k == ' ' || (k == 'd' && del) || k == K_ESC || k == 'q' || k == -1 || k == 3) {
            printf("\x1b[%dF\x1b[J", lines);
            fflush(stdout);
            raw_off();
            if (k == K_ENTER || k == ' ') return sel;
            if (k == 'd') return -2 - sel;
            return -1;
        }
    }
}

static int read_line(const char *prompt, char *buf, size_t n) {
    raw_off();
    printf("%s", prompt);
    fflush(stdout);
    if (!fgets(buf, n, stdin)) { buf[0] = 0; return -1; }
    buf[strcspn(buf, "\r\n")] = 0;
    return 0;
}

static int yes_no(const char *q, int def) {
    char b[16];
    printf("  %s [%s] ", q, def ? "Y/n" : "y/N");
    if (read_line("", b, sizeof b)) return def;
    return b[0] ? (b[0] == 'y' || b[0] == 'Y') : def;
}

static void wait_enter(void) {
    char b[8];
    read_line(D_ "  enter to go back" N_, b, sizeof b);
}

// ---------------------------------------------------------------- chat in the terminal

// one streamed reply from the server; returns the answer text (malloc) or NULL
static char *chat_once(int port, const char *body, int show_think) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in a = {0};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (s < 0 || connect(s, (struct sockaddr *)&a, sizeof a)) { if (s >= 0) close(s); return NULL; }
    char hdr[256];
    const size_t bl = strlen(body);
    int hl = snprintf(hdr, sizeof hdr, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                                       "Content-Length: %zu\r\nConnection: close\r\n\r\n", bl);
    if (send(s, hdr, hl, MSG_NOSIGNAL) != hl || send(s, body, bl, MSG_NOSIGNAL) != (ssize_t)bl) { close(s); return NULL; }
    sbuf_t in = {0}, ans = {0};
    sb_str(&ans, "");
    int in_body = 0, thinking = 0;
    size_t at = 0;
    char *tok = malloc(1 << 16);
    raw_on();   // Esc stops the reply
    for (;;) {
        struct pollfd p[2] = {{s, POLLIN, 0}, {0, POLLIN, 0}};
        if (poll(p, 2, -1) < 0 && errno == EINTR) continue;
        if (p[1].revents & POLLIN) {
            int k = read_key();
            if (k == K_ESC || k == 3) {
                // closing the connection stops this reply (a cancel without an id would also stop
                // another client's request)
                printf(D_ " [stopped]" N_);
                break;
            }
        }
        if (!(p[0].revents & (POLLIN | POLLHUP))) continue;
        char b[8192];
        ssize_t r = recv(s, b, sizeof b, 0);
        if (r <= 0) break;
        sb_add(&in, b, r);
        if (!in_body) {
            char *e = strstr(in.p, "\r\n\r\n");
            if (!e) continue;
            if (strncmp(in.p, "HTTP/1.1 200", 12)) {   // an error: show its text
                printf(R_ "%s" N_, e + 4);
                break;
            }
            in_body = 1;
            at = e + 4 - in.p;
        }
        char *line;
        while ((line = memchr(in.p + at, '\n', in.n - at))) {   // complete SSE lines
            *line = 0;
            char *l = in.p + at;
            at = line + 1 - in.p;
            if (strncmp(l, "data:", 5)) continue;
            l += 5;
            while (*l == ' ') l++;
            if (!strncmp(l, "[DONE]", 6)) continue;
            const char *le = l + strlen(l);
            if (jget(l, le, "reasoning_content", tok, 1 << 16) && tok[0]) {
                if (show_think) {
                    if (!thinking) printf(D_);
                    printf("%s", tok);
                }
                thinking = 1;
            }
            if (jget(l, le, "content", tok, 1 << 16) && tok[0]) {
                if (thinking) { printf(N_ "%s", show_think ? "\n\n" : ""); thinking = 0; }
                printf("%s", tok);
                sb_str(&ans, tok);
            }
            if (strstr(l, "\"error\"") && jget(l, le, "message", tok, 1 << 16))   // {"error":{"message":...}}
                printf(R_ "%s" N_, tok);
            fflush(stdout);
        }
    }
    raw_off();
    printf(N_ "\n");
    close(s);
    free(in.p);
    free(tok);
    return ans.p;
}

static int chat(void) {
    srv_t st = server_status();
    if (st.state != 1 && st.state != 2) {
        printf("  starting the server…\n");
        if (server_ctl("start") || wait_ready()) { wait_enter(); return 0; }
        st = server_status();
    }
    const int port = conf_port();
    printf("\n" A_ B_ "Quarry" N_ " · %s%s\n" D_ "/bye to leave · /clear new chat · /think reasoning on/off · esc stops a reply" N_ "\n",
           st.model[0] ? st.model : "", st.vision ? " · vision" : "");
    // history as JSON message objects
    char **hist = NULL;
    int nh = 0, think = 0;
    char line[16384];
    for (;;) {
        printf("\n" A_ "› " N_);
        fflush(stdout);
        if (!fgets(line, sizeof line, stdin)) { printf("\n"); break; }
        line[strcspn(line, "\r\n")] = 0;
        if (!line[0]) continue;
        if (!strcmp(line, "/bye") || !strcmp(line, "/exit") || !strcmp(line, "/quit")) break;
        if (!strcmp(line, "/clear")) { for (int i = 0; i < nh; i++) free(hist[i]); nh = 0; printf(D_ "new chat" N_ "\n"); continue; }
        if (!strcmp(line, "/think")) { think = !think; printf(D_ "reasoning %s" N_ "\n", think ? "on" : "off"); continue; }
        sbuf_t m = {0};
        sb_str(&m, "{\"role\":\"user\",\"content\":");
        sb_json(&m, line);
        sb_str(&m, "}");
        hist = realloc(hist, sizeof *hist * (nh + 2));
        hist[nh++] = m.p;
        sbuf_t body = {0};
        sb_str(&body, "{\"model\":\"quarry\",\"stream\":true,\"max_tokens\":4096,");
        sb_str(&body, think ? "\"enable_thinking\":true,\"chat_template_kwargs\":{\"enable_thinking\":true},"
                            : "\"enable_thinking\":false,\"chat_template_kwargs\":{\"enable_thinking\":false},");
        sb_str(&body, "\"messages\":[");
        for (int i = 0; i < nh; i++) { if (i) sb_str(&body, ","); sb_str(&body, hist[i]); }
        sb_str(&body, "]}");
        printf("\n");
        char *ans = chat_once(port, body.p, think);
        free(body.p);
        if (!ans) { printf(R_ "could not reach the server on port %d" N_ "\n", port); nh--; free(hist[nh]); continue; }
        sbuf_t a = {0};
        sb_str(&a, "{\"role\":\"assistant\",\"content\":");
        sb_json(&a, ans);
        sb_str(&a, "}");
        hist[nh++] = a.p;
        free(ans);
    }
    for (int i = 0; i < nh; i++) free(hist[i]);
    free(hist);
    return 0;
}

// ---------------------------------------------------------------- menu actions

static void model_label(char *o, size_t n) {
    char cur[4096];
    if (!conf_get("QUARRY_MODEL", cur, sizeof cur) || !cur[0]) { snprintf(o, n, "none yet"); return; }
    // a store model: its name
    char sd[4096];
    store_dir(sd, sizeof sd);
    if (!strncmp(cur, sd, strlen(sd))) {
        char dir[4096];
        snprintf(dir, sizeof dir, "%s", cur);
        if (strrchr(dir, '/')) *strrchr(dir, '/') = 0;
        read_info(dir, "name", o, n);
        if (o[0]) return;
    }
    const char *b = strrchr(cur, '/');
    snprintf(o, n, "%s", b ? b + 1 : cur);
}

// make the server serve this model (restarting it if it runs)
static void use_model(const char *path, const char *mm) {
    srv_t st = server_status();
    if (st.state == 2 && !yes_no("Quarry is answering a request right now. Switch anyway (it stops that request)?", 0)) return;
    conf_set("QUARRY_MODEL", path);
    conf_set("QUARRY_MMPROJ", mm && *mm ? mm : NULL);
    if (st.state) {
        printf("  restarting the server on the new model…\n");
        server_ctl("restart");
        wait_ready();
    } else if (yes_no("Start the server with it now?", 1)) {
        server_ctl("start");
        wait_ready();
    }
}

static void pull_prompt(void) {
    char name[256];
    printf("\n  Name from " B_ "ollama.com/library" N_ " (e.g. qwen3.6:35b-a3b, qwen3-coder:30b, lfm2.5:8b)\n"
           "  or Hugging Face (hf.co/user/repo:Q4_K_M). Quarry runs MoE models: Qwen3/3.5/3.6 MoE,\n"
           "  Mellum, LFM2 MoE, Laguna, Inkling 2.\n");
    if (read_line("  model: ", name, sizeof name) || !name[0]) return;
    char path[4096];
    if (!quarry_pull(name, path, sizeof path)) {
        char d[4096];
        snprintf(d, sizeof d, "%s", path);
        *strrchr(d, '/') = 0;
        strncat(d, "/mmproj.gguf", sizeof d - strlen(d) - 1);
        if (yes_no("Use it now?", 1)) use_model(path, is_file(d) ? d : NULL);
    } else {
        wait_enter();
    }
}

static void models_menu(void) {
    for (;;) {
        printf("  " D_ "looking for models…" N_ "\r");
        fflush(stdout);
        mlist l = {0};
        catalog(&l, 0);
        printf("\x1b[K");
        char cur[4096] = "";
        conf_get("QUARRY_MODEL", cur, sizeof cur);
        const int X = 2;   // the two actions before the models
        const int n = l.n + X;
        char **lab = calloc(n, sizeof *lab), **hint = calloc(n, sizeof *hint);
        lab[0] = strdup("+ Pull a model…");
        hint[0] = strdup("from the Ollama library or Hugging Face, saved in ~/models/quarry");
        lab[1] = strdup("+ Add a model folder…");
        hint[1] = strdup("where you keep GGUF files (QUARRY_MODEL_DIRS)");
        int sel = X;
        for (int i = 0; i < l.n; i++) {
            const mentry *e = &l.v[i];
            char h[256];
            snprintf(h, sizeof h, "%.1f GB · %s%s%s", e->gb, e->arch, e->mmproj[0] ? " · vision" : "",
                     e->src == SRC_OLLAMA ? " · from your Ollama" : e->src == SRC_FILE ? " · file" : "");
            char lb[256];
            snprintf(lb, sizeof lb, "%s%s", e->name, !strcmp(e->path, cur) ? "  ●" : "");
            if (!strcmp(e->path, cur)) sel = i + X;
            lab[i + X] = strdup(lb);
            hint[i + X] = strdup(h);
        }
        char sub[256];
        snprintf(sub, sizeof sub, "%d model%s Quarry can run · ● = the server's model", l.n, l.n == 1 ? "" : "s");
        int k = pick(B_ "Models" N_, sub, n, lab, hint, sel, 1);
        for (int i = 0; i < n; i++) { free(lab[i]); free(hint[i]); }
        free(lab); free(hint);
        if (k == -1) { free(l.v); return; }
        if (k == 0) { free(l.v); pull_prompt(); continue; }
        if (k == 1) {
            free(l.v);
            char d[4096], cur_dirs[8192] = "", nd[12300];
            if (read_line("  folder: ", d, sizeof d) || !d[0]) continue;
            char full[4200];
            if (d[0] == '~') snprintf(full, sizeof full, "%s%s", home_dir(), d + 1); else snprintf(full, sizeof full, "%s", d);
            struct stat st;
            if (stat(full, &st) || !S_ISDIR(st.st_mode)) { printf(R_ "  not a folder: %s" N_ "\n", full); wait_enter(); continue; }
            conf_get("QUARRY_MODEL_DIRS", cur_dirs, sizeof cur_dirs);
            snprintf(nd, sizeof nd, "%s%s%s", cur_dirs, cur_dirs[0] ? ":" : "", full);
            conf_set("QUARRY_MODEL_DIRS", nd);
            printf(G_ "  ✓ added" N_ "\n");
            continue;
        }
        if (k <= -2 - X) {   // d on a model: remove it from the store
            mentry e = l.v[-k - 2 - X];
            free(l.v);
            if (e.src != SRC_STORE) { printf("  %s is not in Quarry's store (%s); remove it there\n", e.name, e.src == SRC_OLLAMA ? "it is Ollama's: ollama rm" : e.path); wait_enter(); continue; }
            if (!strcmp(e.path, cur)) { printf("  that is the server's model; pick another one first\n"); wait_enter(); continue; }
            char q[300];
            snprintf(q, sizeof q, "Remove %s?", e.name);
            if (yes_no(q, 0)) quarry_rm(e.name);
            continue;
        }
        if (k < X) { free(l.v); continue; }
        mentry e = l.v[k - X];
        free(l.v);
        char path[4096], mm[4096] = "";
        snprintf(path, sizeof path, "%s", e.path);
        snprintf(mm, sizeof mm, "%s", e.mmproj);
        if (e.src == SRC_OLLAMA) {   // save it in the store (a link: no second copy)
            if (store_put(e.name, e.path, e.mmproj, "ollama", path, sizeof path)) { wait_enter(); continue; }
            if (mm[0]) { snprintf(mm, sizeof mm, "%s", path); *strrchr(mm, '/') = 0; strncat(mm, "/mmproj.gguf", sizeof mm - strlen(mm) - 1); }
            printf("  saved %s in Quarry's store (linked to Ollama's file, no copy)\n", e.name);
        }
        if (strcmp(path, cur)) use_model(path, mm);
        return;
    }
}

static double meminfo_gb(const char *key) {
    FILE *f = fopen("/proc/meminfo", "r");
    char line[256];
    double v = 0;
    while (f && fgets(line, sizeof line, f))
        if (!strncmp(line, key, strlen(key))) v = atof(line + strlen(key) + 1) / 1048576.0;
    if (f) fclose(f);
    return v;
}

static int cache_menu(void) {
    char cur[64] = "", model[4096] = "", arch[48];
    conf_get("QUARRY_CACHE_GB", cur, sizeof cur);
    const double total = meminfo_gb("MemTotal"), avail = meminfo_gb("MemAvailable");
    double gb = 0, ex = 0;
    printf("\n" B_ "  Expert cache" N_ "\n"
           "  MoE models keep their most used experts in RAM and read the rest from the SSD.\n"
           "  More RAM for the cache = fewer SSD reads = faster, as long as the rest of the\n"
           "  machine still has room.\n\n");
    printf("  RAM: %.1f GB total, %.1f GB available now\n", total, avail);
    if (conf_get("QUARRY_MODEL", model, sizeof model) && gguf_facts(model, arch, sizeof arch, &gb, &ex))
        printf("  this model's experts: %.1f GB (more cache than that does nothing)\n", ex);
    printf("  now: %s\n\n", cur[0] ? cur : "auto (sized from free RAM at start)");
    char in[64];
    if (read_line("  GB for experts (a number, 'auto', or enter to keep): ", in, sizeof in) || !in[0]) return 0;
    if (!strcmp(in, "auto")) conf_set("QUARRY_CACHE_GB", NULL);
    else {
        char *end;
        const double v = strtod(in, &end);
        if (*end || v < 0.5 || (total > 0 && v > total - 1)) {
            printf(R_ "  not a usable size: give 0.5 to %.0f GB" N_ "\n", total - 1);
            wait_enter();
            return 0;
        }
        char vs[32];
        snprintf(vs, sizeof vs, "%g", v);
        conf_set("QUARRY_CACHE_GB", vs);
        if (ex > 0 && v > ex) printf("  note: the model's experts are only %.1f GB\n", ex);
    }
    printf(G_ "  ✓ saved" N_ "\n");
    return 1;
}

// ---------------------------------------------------------------- settings

static void ctx_label(const char *v, char *o, size_t n) {
    const long c = atol(v);
    if (c >= 1024 && c % 1024 == 0) snprintf(o, n, "%ldk tokens", c / 1024);
    else snprintf(o, n, "%s tokens", v);
}

static int ctx_menu(void) {
    char cur[32] = "16384";
    conf_get("QUARRY_CTX", cur, sizeof cur);
    static const char *v[] = {"8192", "16384", "32768", "65536", "131072"};
    char *lab[6], *hint[6], cl[32];
    char lb[5][16];
    int sel = 1;
    for (int i = 0; i < 5; i++) {
        snprintf(lb[i], sizeof lb[i], "%ldk", atol(v[i]) / 1024);
        lab[i] = lb[i];
        hint[i] = !strcmp(v[i], cur) ? "← now" : "";
        if (!strcmp(v[i], cur)) sel = i;
    }
    lab[5] = "Other…"; hint[5] = "";
    ctx_label(cur, cl, sizeof cl);
    char sub[200];
    snprintf(sub, sizeof sub, "  now %s. The longest chat the model can hold. Quarry sets RAM aside for it,\n"
                              "  so a smaller context leaves more RAM for the expert cache (auto size).", cl);
    const int k = pick(B_ "Context size" N_, sub, 6, lab, hint, sel, 0);
    if (k < 0) return 0;
    char in[32];
    if (k < 5) snprintf(in, sizeof in, "%s", v[k]);
    else {
        if (read_line("  tokens (2048 to 262144, enter to keep): ", in, sizeof in) || !in[0]) return 0;
        char *end;
        const long c = strtol(in, &end, 10);
        if (*end || c < 2048 || c > 262144) { printf(R_ "  not a usable size" N_ "\n"); wait_enter(); return 0; }
    }
    if (!strcmp(in, cur)) return 0;
    conf_set("QUARRY_CTX", in);
    printf(G_ "  ✓ saved" N_ "\n");
    return 1;
}

static int vision_menu(void) {
    char cur[4096] = "", model[4096] = "", found[4096] = "";
    conf_get("QUARRY_MMPROJ", cur, sizeof cur);
    const int off = !strcmp(cur, "none");
    if (!cur[0] && conf_get("QUARRY_MODEL", model, sizeof model)) quarry_find_mmproj(model, found, sizeof found);
    const char *proj = off ? "" : cur[0] ? cur : found;
    struct stat sb;
    char h_on[200] = "", sub[300];
    if (proj[0] && !stat(proj, &sb)) snprintf(h_on, sizeof h_on, "lets the model see images (%.1f GB of RAM)", sb.st_size / 1e9);
    else snprintf(h_on, sizeof h_on, "no vision projector found for this model");
    snprintf(sub, sizeof sub, "  now %s", off ? "off" : proj[0] ? "on" : "on, but no projector for this model");
    char *lab[] = {"On", "Off"}, *hint[] = {h_on, "frees that RAM; images get a short note instead"};
    const int k = pick(B_ "Vision" N_, sub, 2, lab, hint, off, 0);
    if (k < 0 || k == off) return 0;
    if (k == 1) conf_set("QUARRY_MMPROJ", "none");
    else conf_set("QUARRY_MMPROJ", NULL);   // auto: the projector that matches the model
    printf(G_ "  ✓ saved" N_ "\n");
    return 1;
}

static int port_menu(void) {
    char in[32];
    printf("\n" B_ "  Port" N_ "\n  now %d. Apps that use Quarry (openLLinuxM, opencode, Cinder) must be told the new one.\n\n", conf_port());
    if (read_line("  port (1024 to 65535, enter to keep): ", in, sizeof in) || !in[0]) return 0;
    char *end;
    const long v = strtol(in, &end, 10);
    if (*end || v < 1024 || v > 65535) { printf(R_ "  not a usable port" N_ "\n"); wait_enter(); return 0; }
    if (v == conf_port()) return 0;
    conf_set("QUARRY_PORT", in);
    printf(G_ "  ✓ saved" N_ "\n");
    return 1;
}

static int prefix_menu(void) {
    char cur[32] = "", in[32];
    conf_get("QUARRY_PREFIX_MB", cur, sizeof cur);
    printf("\n" B_ "  Prompt cache on disk" N_ "\n"
           "  Saved system prompts, so an app's prompt is read once instead of on every request.\n"
           "  now %s MB (0 turns it off)\n\n", cur[0] ? cur : "3000");
    if (read_line("  MB on disk (enter to keep): ", in, sizeof in) || !in[0]) return 0;
    char *end;
    const long v = strtol(in, &end, 10);
    if (*end || v < 0) { printf(R_ "  not a usable size" N_ "\n"); wait_enter(); return 0; }
    if (v == 0) conf_set("QUARRY_PREFIX_DIR", "");
    else { conf_set("QUARRY_PREFIX_DIR", NULL); conf_set("QUARRY_PREFIX_MB", in); }
    printf(G_ "  ✓ saved" N_ "\n");
    return 1;
}

// automatic updates: the quarry-update timer (the same units install.sh writes), checked hourly;
// an update restarts the server only when it is idle
static int autoupd_on(void) {
    char *av[] = {"systemctl", "--user", "is-enabled", "-q", "quarry-update.timer", NULL};
    return have_systemd() && run_argv(av, 1) == 0;
}

static int autoupd_set(int on) {
    if (!have_systemd()) { printf(R_ "  automatic updates need systemd; update by hand with: quarry update" N_ "\n"); wait_enter(); return -1; }
    if (on) {
        char exe[4096], sh[4200], up[4096], dir[4096];
        self_exe(exe, sizeof exe);
        for (int i = 0; i < 3; i++) { char *sl = strrchr(exe, '/'); if (sl) *sl = 0; }   // <root>/quarry/build/quarry
        snprintf(sh, sizeof sh, "%s/install.sh", exe);
        if (!is_file(sh)) { printf(R_ "  no install.sh at %s: this copy wasn't installed from the repo" N_ "\n", sh); wait_enter(); return -1; }
        unit_path(up, sizeof up);
        snprintf(dir, sizeof dir, "%s", up);
        *strrchr(dir, '/') = 0;
        mkdirs(dir);
        char path[4200];
        snprintf(path, sizeof path, "%s/quarry-update.service", dir);
        FILE *f = fopen(path, "w");
        if (!f) return -1;
        fprintf(f, "[Unit]\nDescription=Quarry update check\nAfter=network-online.target\n\n[Service]\nType=oneshot\nNice=10\n"
                   "ExecStart=/usr/bin/env bash \"%s\" --update\n", sh);
        fclose(f);
        snprintf(path, sizeof path, "%s/quarry-update.timer", dir);
        if (!(f = fopen(path, "w"))) return -1;
        fprintf(f, "[Unit]\nDescription=Check for Quarry updates every hour\n\n[Timer]\nOnBootSec=15min\nOnUnitActiveSec=1h\n"
                   "RandomizedDelaySec=10min\nPersistent=true\n\n[Install]\nWantedBy=timers.target\n");
        fclose(f);
        char *rl[] = {"systemctl", "--user", "daemon-reload", NULL};
        run_argv(rl, 1);
    }
    char *av[] = {"systemctl", "--user", on ? "enable" : "disable", "-q", "--now", "quarry-update.timer", NULL};
    return run_argv(av, 1);
}

static void autoupd_menu(void) {
    const int on = autoupd_on();
    char *lab[] = {"On", "Off"};
    char *hint[] = {"check every hour; restart the server only when it's idle", "update by hand: Update Quarry, or quarry update"};
    const int k = pick(B_ "Automatic updates" N_, on ? "  now on" : "  now off", 2, lab, hint, !on, 0);
    if (k < 0 || k == !on) return;
    if (!autoupd_set(k == 0)) printf(G_ "  ✓ automatic updates %s" N_ "\n", k == 0 ? "on" : "off");
}

static void settings_menu(void) {
    int changed = 0, sel = 0;
    const int port0 = conf_port();
    for (;;) {
        char cache[64], ctx[32] = "16384", ctxl[32], mm[4096] = "", pre[32] = "", pdir[8] = "x";
        if (!conf_get("QUARRY_CACHE_GB", cache, sizeof cache)) snprintf(cache, sizeof cache, "auto (from free RAM)");
        else strncat(cache, " GB", sizeof cache - strlen(cache) - 1);
        conf_get("QUARRY_CTX", ctx, sizeof ctx);
        ctx_label(ctx, ctxl, sizeof ctxl);
        conf_get("QUARRY_MMPROJ", mm, sizeof mm);
        conf_get("QUARRY_PREFIX_MB", pre, sizeof pre);
        const int pre_off = conf_get("QUARRY_PREFIX_DIR", pdir, sizeof pdir) && !pdir[0];
        char h_pre[64], h_port[32];
        if (pre_off) snprintf(h_pre, sizeof h_pre, "off");
        else snprintf(h_pre, sizeof h_pre, "%s MB", pre[0] ? pre : "3000");
        snprintf(h_port, sizeof h_port, "%d", conf_port());
        char *lab[] = {"Expert cache", "Context size", "Vision", "Port", "Prompt cache on disk", "Automatic updates", "Back"};
        char *hint[] = {cache, ctxl, !strcmp(mm, "none") ? "off" : "on", h_port, h_pre,
                        autoupd_on() ? "on (hourly)" : "off", changed ? "and apply" : ""};
        const int k = pick(A_ B_ "Settings" N_, "  saved in ~/.config/quarry/quarry.env; the server uses them after a restart", 7, lab, hint, sel, 0);
        if (k < 0 || k == 6) break;
        sel = k;
        switch (k) {
        case 0: changed |= cache_menu(); break;
        case 1: changed |= ctx_menu(); break;
        case 2: changed |= vision_menu(); break;
        case 3: changed |= port_menu(); break;
        case 4: changed |= prefix_menu(); break;
        case 5: autoupd_menu(); break;   // takes effect right away, no restart
        }
    }
    if (!changed) return;
    srv_t st = server_status_on(port0);   // a running server still listens on the port it started with
    if (!st.state) return;   // used on the next start
    if (st.state == 2) printf(A_ "  Quarry is answering a request right now: restarting stops it." N_ "\n");
    if (yes_no("Restart the server to use the new settings now?", st.state == 1)) {
        server_ctl("restart");
        wait_ready();
    } else printf("  they apply the next time the server starts\n");
}

// an app that uses Quarry's API: asked for, never started on its own
static void apps_menu(void) {
    char *lab[4], *hint[4];
    char url[64];
    snprintf(url, sizeof url, "http://127.0.0.1:%d", conf_port());
    int n = 0;
    lab[n] = "openLLinuxM"; hint[n++] = have_cmd("openllinuxm") ? "coding agent in this terminal" : "coding agent (not installed: github.com/randomdevtom/openllinuxm)";
    lab[n] = "opencode"; hint[n++] = have_cmd("opencode") ? "coding agent (provider: quarry)" : "not installed";
    lab[n] = "Chat in the browser"; hint[n++] = url;
    int k = pick(B_ "Launch with Quarry" N_, "starts the server first if needed", n, lab, hint, 0, 0);
    if (k < 0) return;
    if (k == 0 && !have_cmd("openllinuxm")) { printf("  install it: git clone https://github.com/randomdevtom/openllinuxm && cd openllinuxm && make install\n"); wait_enter(); return; }
    if (k == 1 && !have_cmd("opencode")) { printf("  install opencode first (opencode.ai); Quarry's installer can add the provider: ./install.sh --opencode\n"); wait_enter(); return; }
    srv_t st = server_status();
    if (!st.state) {
        char m[8];
        if (!conf_get("QUARRY_MODEL", m, sizeof m)) { printf("  pick a model first\n"); wait_enter(); return; }
        printf("  starting the server…\n");
        if (server_ctl("start") || wait_ready()) { wait_enter(); return; }
    }
    if (k == 2) {
        char *av[] = {"xdg-open", url, NULL};
        spawn_detached(av);
        printf("  opened %s\n", url);
        return;
    }
    raw_off();
    fflush(stdout);
    if (k == 0) {
        char *av[] = {"openllinuxm", "--url", url, "-m", "quarry", NULL};
        execvp(av[0], av);
    } else {
        char *av[] = {"opencode", NULL};
        execvp(av[0], av);
    }
    perror("launch");
    wait_enter();
}

int quarry_menu(void) {
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    atexit(raw_off);
    for (;;) {
        srv_t st = server_status();
        char mlabel[256], cache[64], state[300];
        model_label(mlabel, sizeof mlabel);
        if (!conf_get("QUARRY_CACHE_GB", cache, sizeof cache)) snprintf(cache, sizeof cache, "auto");
        else strncat(cache, " GB", sizeof cache - strlen(cache) - 1);
        if (st.state == 1) snprintf(state, sizeof state, G_ "●" N_ D_ " running on :%d%s" N_, conf_port(), st.vision ? " · vision" : "");
        else if (st.state == 2) snprintf(state, sizeof state, A_ "●" N_ D_ " busy (answering a request) on :%d" N_, conf_port());
        else snprintf(state, sizeof state, D_ "○ stopped" N_);
        char title[600];
        snprintf(title, sizeof title, A_ B_ "Quarry" N_ "  %s", state);
        char h_model[300], h_cache[160], h_srv[64], ctx[32] = "16384";
        snprintf(h_model, sizeof h_model, "%s", mlabel);
        conf_get("QUARRY_CTX", ctx, sizeof ctx);
        snprintf(h_cache, sizeof h_cache, "expert cache %s · context %ldk · port %d", cache, atol(ctx) / 1024, conf_port());
        snprintf(h_srv, sizeof h_srv, "%s", st.state ? "stop it and free the RAM" : "serve the model in the background");
        char *lab[] = {"Chat", "Model", "Launch an app…", "Settings", st.state ? "Stop server" : "Start server", "Update Quarry", "Quit"};
        char *hint[] = {"talk to the model here", h_model, "openLLinuxM, opencode, chat in the browser", h_cache, h_srv,
                        "pull the latest version and rebuild", ""};
        int k = pick(title, NULL, 7, lab, hint, 0, 0);
        if (k < 0 || k == 6) return 0;
        char m[8];
        const int have_model = conf_get("QUARRY_MODEL", m, sizeof m) && m[0];
        if ((k == 0 || k == 2 || (k == 4 && !st.state)) && !have_model) { printf("  no model yet: pick or pull one\n"); models_menu(); continue; }
        switch (k) {
        case 0: chat(); break;
        case 1: models_menu(); break;
        case 2: apps_menu(); break;
        case 3: settings_menu(); break;
        case 4:
            if (st.state) {
                if (st.state == 2 && !yes_no("Quarry is answering a request right now. Stop it anyway?", 0)) break;
                server_ctl("stop");
                printf("  stopped\n");
            } else {
                server_ctl("start");
                wait_ready();
            }
            break;
        case 5: {
            char exe[4096];
            self_exe(exe, sizeof exe);
            char *av[] = {exe, "update", NULL};
            run_argv(av, 0);
            wait_enter();
            break;
        }
        }
    }
}
