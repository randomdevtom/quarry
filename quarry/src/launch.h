// Quarry: the menu (plain `quarry`) and the model store (quarry pull / list / rm, model names).
#pragma once
#include <stddef.h>

// architectures Quarry runs
int quarry_arch_ok(const char *arch);
// the interactive menu
int quarry_menu(void);
// quarry list [--all]: models in the store, in ~/models, and supported ones in a local Ollama
int quarry_list(int all);
// quarry pull NAME: from the Ollama registry (qwen3.6:35b, user/model:tag, hf.co/user/repo:Q4_K_M);
// blobs a local Ollama already has are linked, not downloaded. out (optional): the saved model path
int quarry_pull(const char *name, char *out, size_t n);
// quarry rm NAME
int quarry_rm(const char *name);
// -m ARG: a file path as it is, else a model name: from the store, imported from a local Ollama,
// or pulled. path gets the GGUF, mm its vision projector ("" if none). 0 on success
int quarry_resolve(const char *arg, char *path, size_t n, char *mm, size_t mn);
// the vision projector for a model file: mmproj.gguf in its own store folder, or an mmproj*.gguf
// next to it whose name matches the model's (every word of the projector's name, quant and
// precision words aside, is in the model's name) and whose projection width is the model's
// embedding width. 0 and the path if found
int quarry_find_mmproj(const char *model, char *out, size_t n);
