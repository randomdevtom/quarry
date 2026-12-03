#define _GNU_SOURCE
#include "qgguf.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

// Buffered sequential reader for the header (header is small, a few MB).
typedef struct {
    int fd;
    uint8_t *buf;
    size_t len, pos;
    uint64_t file_pos;   // file position of buf[0]
} rd_t;

static int rd_fill(rd_t *r, size_t need) {
    if (r->len - r->pos >= need) return 0;
    size_t keep = r->len - r->pos;
    memmove(r->buf, r->buf + r->pos, keep);
    r->file_pos += r->pos;
    r->len = keep;
    r->pos = 0;
    size_t cap = 1 << 22;
    if (need > cap) return -1;
    while (r->len < need) {
        ssize_t n = pread(r->fd, r->buf + r->len, cap - r->len, r->file_pos + r->len);
        if (n <= 0) return -1;
        r->len += n;
    }
    return 0;
}

static int rd_bytes(rd_t *r, void *dst, size_t n) {
    if (rd_fill(r, n)) return -1;
    memcpy(dst, r->buf + r->pos, n);
    r->pos += n;
    return 0;
}

#define RD(r, v) rd_bytes((r), &(v), sizeof(v))

static char *rd_str(rd_t *r) {
    uint64_t n;
    if (RD(r, n) || n > (1u << 22)) return NULL;   // longer than the read buffer: corrupt
    char *s = malloc(n + 1);
    if (!s) return NULL;
    if (rd_bytes(r, s, n)) { free(s); return NULL; }
    s[n] = 0;
    return s;
}

static size_t vtype_size(int t) {
    switch (t) {
    case GV_U8: case GV_I8: case GV_BOOL: return 1;
    case GV_U16: case GV_I16: return 2;
    case GV_U32: case GV_I32: case GV_F32: return 4;
    case GV_U64: case GV_I64: case GV_F64: return 8;
    default: return 0;
    }
}

static int64_t widen_int(int t, const void *p) {
    switch (t) {
    case GV_U8: return *(uint8_t *)p;   case GV_I8: return *(int8_t *)p;
    case GV_U16: return *(uint16_t *)p; case GV_I16: return *(int16_t *)p;
    case GV_U32: return *(uint32_t *)p; case GV_I32: return *(int32_t *)p;
    case GV_U64: return (int64_t)*(uint64_t *)p; case GV_I64: return *(int64_t *)p;
    case GV_BOOL: return *(uint8_t *)p;
    default: return 0;
    }
}

// a corrupt or hostile header: every count and size is checked against the file before use
#define BAD(...) do { fprintf(stderr, "gguf: " __VA_ARGS__); fputc('\n', stderr); goto fail; } while (0)
int qg_open(qg_file *g, const char *path) {
    memset(g, 0, sizeof *g);
    g->fd = open(path, O_RDONLY);
    if (g->fd < 0) { perror(path); return -1; }
    struct stat st;
    if (fstat(g->fd, &st)) { perror(path); close(g->fd); g->fd = -1; return -1; }
    g->file_size = st.st_size;
    const uint64_t fsz = (uint64_t)st.st_size;

    rd_t r = {g->fd, malloc(1 << 22), 0, 0, 0};
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!r.buf) BAD("out of memory");
    if (RD(&r, magic) || magic != 0x46554747) BAD("not a GGUF file");
    if (RD(&r, version) || version != 3) BAD("unsupported GGUF version %u", version);
    if (RD(&r, n_tensors) || RD(&r, n_kv)) BAD("truncated header");
    // each metadata entry takes >= 12 bytes, each tensor entry >= 24: more than the file holds is corrupt
    if (n_kv > fsz / 12 || n_tensors > fsz / 24 || n_kv > 0x7fffffff || n_tensors > 0x7fffffff) BAD("bad counts (corrupt file)");
    g->n_kv = (int)n_kv;
    g->kv = calloc(n_kv ? n_kv : 1, sizeof(qg_kv));
    if (!g->kv) BAD("out of memory");
    g->alignment = 32;

    for (uint64_t k = 0; k < n_kv; k++) {
        qg_kv *kv = &g->kv[k];
        kv->key = rd_str(&r);
        if (!kv->key) BAD("bad metadata key %d (corrupt or truncated file)", (int)k);
        uint32_t t = 0;
        if (RD(&r, t)) BAD("truncated metadata");
        kv->type = t;
        if (t == GV_STR) {
            if (!(kv->s = rd_str(&r))) BAD("bad string in %s", kv->key);
        } else if (t == GV_ARR) {
            uint32_t at = 0;
            uint64_t an = 0;
            if (RD(&r, at) || RD(&r, an)) BAD("truncated metadata");
            kv->arr_type = at;
            kv->arr_n = an;
            if (at == GV_STR) {
                if (an > fsz / 8) BAD("bad array length in %s", kv->key);   // each string has an 8-byte length
                char **ss = calloc(an ? an : 1, sizeof(char *));
                if (!ss) BAD("out of memory");
                kv->arr = ss;
                for (uint64_t j = 0; j < an; j++) if (!(ss[j] = rd_str(&r))) BAD("bad string in %s", kv->key);
            } else {
                size_t es = vtype_size(at);
                if (!es || an > fsz / es) BAD("bad array in %s", kv->key);   // unknown/nested type, or longer than the file
                kv->arr = malloc(an * es + 1);
                if (!kv->arr) BAD("out of memory");
                // arrays can be large (token types, merges are strings): read in chunks
                uint8_t *dst = kv->arr;
                uint64_t left = an * es;
                while (left) {
                    size_t chunk = left > (1 << 20) ? (1 << 20) : left;
                    if (rd_bytes(&r, dst, chunk)) BAD("truncated array in %s", kv->key);
                    dst += chunk;
                    left -= chunk;
                }
            }
        } else {
            uint8_t v[8] = {0};
            size_t es = vtype_size(t);
            if (!es || rd_bytes(&r, v, es)) BAD("bad value type %u for %s", t, kv->key);
            if (t == GV_F32) kv->f = *(float *)v;
            else if (t == GV_F64) kv->f = *(double *)v;
            else kv->i = widen_int(t, v);
        }
        if (!strcmp(kv->key, "general.alignment") && t != GV_STR && t != GV_ARR && kv->i > 0) g->alignment = (uint32_t)kv->i;
    }

    g->n_tensors = (int)n_tensors;
    g->tensors = calloc(n_tensors ? n_tensors : 1, sizeof(qg_tensor));
    if (!g->tensors) BAD("out of memory");
    for (uint64_t j = 0; j < n_tensors; j++) {
        qg_tensor *t = &g->tensors[j];
        t->name = rd_str(&r);
        uint32_t nd = 0;
        if (!t->name || RD(&r, nd) || nd > 4) BAD("bad tensor %d header (corrupt or unsupported file)", (int)j);
        t->n_dims = nd;
        for (int d = 0; d < 4; d++) t->ne[d] = 1;
        uint64_t n = 1;
        for (uint32_t d = 0; d < nd; d++) {
            uint64_t ne = 0;
            if (RD(&r, ne) || ne == 0 || ne > (1ull << 40) || __builtin_mul_overflow(n, ne, &n)) BAD("bad shape for tensor %s", t->name);
            t->ne[d] = (int64_t)ne;
        }
        uint32_t ty = 0;
        uint64_t off = 0;
        if (RD(&r, ty) || RD(&r, off)) BAD("truncated tensor header");
        t->type = ty;
        t->offset = off;  // relative for now
        if (n > fsz * 8) BAD("tensor %s is larger than the file", t->name);   // no type stores < 1 bit per value
        t->nbytes = qg_row_bytes(ty, (int64_t)n);
    }
    uint64_t hdr_end = r.file_pos + r.pos;
    if (g->alignment == 0) g->alignment = 32;   // GGUF's default; 0 would divide by zero
    g->data_offset = (hdr_end + g->alignment - 1) / g->alignment * g->alignment;
    for (int j = 0; j < g->n_tensors; j++) {
        const uint64_t rel = g->tensors[j].offset;
        if (rel > fsz || g->data_offset > fsz - rel) BAD("tensor %s runs past the end of the file (incomplete download?)", g->tensors[j].name);
        g->tensors[j].offset += g->data_offset;
        if (g->tensors[j].nbytes > fsz - g->tensors[j].offset)
            BAD("tensor %s runs past the end of the file (incomplete download?)", g->tensors[j].name);
    }
    free(r.buf);
    return 0;
fail:
    free(r.buf);
    close(g->fd);
    g->fd = -1;
    return -1;
}
#undef BAD

void qg_close(qg_file *g) {
    if (g->fd >= 0) close(g->fd);
    // metadata intentionally leaked at exit (process-lifetime object)
}

const qg_kv *qg_find_kv(const qg_file *g, const char *key) {
    for (int k = 0; k < g->n_kv; k++)
        if (!strcmp(g->kv[k].key, key)) return &g->kv[k];
    return NULL;
}

int64_t qg_get_int(const qg_file *g, const char *key, int64_t def) {
    const qg_kv *kv = qg_find_kv(g, key);
    return kv ? kv->i : def;
}

double qg_get_float(const qg_file *g, const char *key, double def) {
    const qg_kv *kv = qg_find_kv(g, key);
    if (!kv) return def;
    return (kv->type == GV_F32 || kv->type == GV_F64) ? kv->f : (double)kv->i;
}

const char *qg_get_str(const qg_file *g, const char *key) {
    const qg_kv *kv = qg_find_kv(g, key);
    return kv && kv->type == GV_STR ? kv->s : NULL;
}

const qg_tensor *qg_find_tensor(const qg_file *g, const char *name) {
    for (int j = 0; j < g->n_tensors; j++)
        if (!strcmp(g->tensors[j].name, name)) return &g->tensors[j];
    return NULL;
}

// every GGML type: id, name, bytes per block, elements per block (sizes as in ggml)
static const struct { int id; const char *name; int bytes, elems; } QG_TYPES[] = {
    {0, "F32", 4, 1},        {1, "F16", 2, 1},        {2, "Q4_0", 18, 32},     {3, "Q4_1", 20, 32},
    {6, "Q5_0", 22, 32},     {7, "Q5_1", 24, 32},     {8, "Q8_0", 34, 32},     {9, "Q8_1", 36, 32},
    {10, "Q2_K", 84, 256},   {11, "Q3_K", 110, 256},  {12, "Q4_K", 144, 256},  {13, "Q5_K", 176, 256},
    {14, "Q6_K", 210, 256},  {15, "Q8_K", 292, 256},  {16, "IQ2_XXS", 66, 256}, {17, "IQ2_XS", 74, 256},
    {18, "IQ3_XXS", 98, 256}, {19, "IQ1_S", 50, 256}, {20, "IQ4_NL", 18, 32},  {21, "IQ3_S", 110, 256},
    {22, "IQ2_S", 82, 256},  {23, "IQ4_XS", 136, 256}, {24, "I8", 1, 1},       {25, "I16", 2, 1},
    {26, "I32", 4, 1},       {27, "I64", 8, 1},       {28, "F64", 8, 1},       {29, "IQ1_M", 56, 256},
    {30, "BF16", 2, 1},      {34, "TQ1_0", 54, 256},  {35, "TQ2_0", 66, 256},  {39, "MXFP4", 17, 32},
    {40, "NVFP4", 36, 64},   {41, "Q1_0", 18, 128},   {42, "Q2_0", 18, 64},    {43, "F8_E4M3", 1, 1},
};
static int qg_type_index(int type) {
    for (unsigned i = 0; i < sizeof QG_TYPES / sizeof *QG_TYPES; i++)
        if (QG_TYPES[i].id == type) return (int)i;
    return -1;
}

size_t qg_type_block_bytes(int type) {
    const int i = qg_type_index(type);
    return i < 0 ? 0 : QG_TYPES[i].bytes;
}

int qg_type_block_elems(int type) {
    const int i = qg_type_index(type);
    return i < 0 ? 0 : QG_TYPES[i].elems;
}

const char *qg_type_name(int type) {
    if (type == 100) return "Q4_KR";   // Quarry's in-place reordered Q4_K
    const int i = qg_type_index(type);
    return i < 0 ? "?" : QG_TYPES[i].name;
}

uint64_t qg_row_bytes(int type, int64_t n) {
    int be = qg_type_block_elems(type);
    if (!be) return 0;
    return (uint64_t)(n / be) * qg_type_block_bytes(type);
}

int64_t qg_arr_int(const qg_kv *kv, uint64_t i) {
    if (kv->type != GV_ARR || i >= kv->arr_n || kv->arr_type == GV_STR) return -1;
    return widen_int(kv->arr_type, (const uint8_t *)kv->arr + i * vtype_size(kv->arr_type));
}
