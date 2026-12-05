#include "../include/sentencepiece_bridge.h"

#include <sentencepiece_processor.h>

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" int llm_sp_available(void) { return 1; }

extern "C" void *llm_sp_load(const char *model_path)
{
    if (!model_path)
        return nullptr;
    auto *processor = new sentencepiece::SentencePieceProcessor();
    if (!processor->Load(model_path).ok())
    {
        delete processor;
        return nullptr;
    }
    return processor;
}

extern "C" void llm_sp_free(void *opaque)
{
    delete static_cast<sentencepiece::SentencePieceProcessor *>(opaque);
}

extern "C" int llm_sp_encode(void *opaque, const char *text,
                               uint32_t **ids, size_t *count)
{
    if (!opaque || !text || !ids || !count)
        return -1;
    *ids = nullptr;
    *count = 0;
    std::vector<int> encoded;
    auto *processor = static_cast<sentencepiece::SentencePieceProcessor *>(opaque);
    if (!processor->Encode(text, &encoded).ok())
        return -1;
    if (encoded.empty())
        return 0;
    auto *result = static_cast<uint32_t *>(std::malloc(encoded.size() * sizeof(uint32_t)));
    if (!result)
        return -1;
    for (size_t i = 0; i < encoded.size(); ++i)
    {
        if (encoded[i] < 0)
        {
            std::free(result);
            return -1;
        }
        result[i] = static_cast<uint32_t>(encoded[i]);
    }
    *ids = result;
    *count = encoded.size();
    return 0;
}

extern "C" int llm_sp_decode(void *opaque, const uint32_t *ids, size_t count,
                              char **text, size_t *text_length)
{
    if (!opaque || (count && !ids) || !text || !text_length)
        return -1;
    *text = nullptr;
    *text_length = 0;
    std::vector<int> encoded;
    encoded.reserve(count);
    for (size_t i = 0; i < count; ++i)
    {
        if (ids[i] > static_cast<uint32_t>(INT32_MAX))
            return -1;
        encoded.push_back(static_cast<int>(ids[i]));
    }
    std::string decoded;
    auto *processor = static_cast<sentencepiece::SentencePieceProcessor *>(opaque);
    if (!processor->Decode(encoded, &decoded).ok())
        return -1;
    auto *result = static_cast<char *>(std::malloc(decoded.size() + 1));
    if (!result)
        return -1;
    std::memcpy(result, decoded.data(), decoded.size());
    result[decoded.size()] = '\0';
    *text = result;
    *text_length = decoded.size();
    return 0;
}

extern "C" int32_t llm_sp_piece_to_id(void *opaque, const char *piece)
{
    if (!opaque || !piece)
        return -1;
    return static_cast<sentencepiece::SentencePieceProcessor *>(opaque)->PieceToId(piece);
}

extern "C" int32_t llm_sp_bos_id(void *opaque)
{
    return opaque ? static_cast<sentencepiece::SentencePieceProcessor *>(opaque)->bos_id() : -1;
}

extern "C" int32_t llm_sp_eos_id(void *opaque)
{
    return opaque ? static_cast<sentencepiece::SentencePieceProcessor *>(opaque)->eos_id() : -1;
}
