#pragma once

#include "llama.h"

#include <initializer_list>

struct vocabulary_piece_override {
  llama_token id;
  const char *piece;
  llama_token_type type = LLAMA_TOKEN_TYPE_NORMAL;
};

inline constexpr std::initializer_list<vocabulary_piece_override>
    grammar_top_k_pieces = {
        {224, "{"},
        {225, "}"},
        {226, "\""},
        {227, ":"},
        {228, "\\"},
        {229, "u"},
        {230, "2"},
        {231, "0"},
        {232, "a"},
        {233, "c"},
        {234, "<0x82>", LLAMA_TOKEN_TYPE_BYTE},
        {235, "<0xAC>", LLAMA_TOKEN_TYPE_BYTE},
};
