#include <jni.h>
#include <android/log.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

namespace {
constexpr int max_edge = 448;
constexpr int max_new_tokens = 8;
constexpr int context_size = 1024;
constexpr int batch_size = 256;
std::once_flag backend_once;

void gate_log(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
        __android_log_write(level == GGML_LOG_LEVEL_ERROR ? ANDROID_LOG_ERROR : ANDROID_LOG_WARN,
                            "LeafGateNative", text);
    }
}

template <typename T, void (*Destroy)(T *)>
using owned = std::unique_ptr<T, decltype(Destroy)>;

struct Gate {
    owned<llama_model, llama_model_free> language{nullptr, llama_model_free};
    owned<mtmd_context, mtmd_free> vision{nullptr, mtmd_free};
    int threads;

    Gate(const char * language_path, const char * vision_path, int count) : threads(count) {
        std::call_once(backend_once, [] {
            llama_log_set(gate_log, nullptr);
            mtmd_helper_log_set(gate_log, nullptr);
            llama_backend_init();
        });
        auto model_params = llama_model_default_params();
        model_params.n_gpu_layers = 0;
        model_params.load_mode = LLAMA_LOAD_MODE_MMAP;
        language.reset(llama_model_load_from_file(language_path, model_params));
        if (!language) throw std::runtime_error("Cannot load Qwen3-VL language weights");

        auto vision_params = mtmd_context_params_default();
        vision_params.use_gpu = false;
        vision_params.print_timings = false;
        vision_params.warmup = false;
        vision_params.n_threads = threads;
        vision_params.image_max_tokens = 196;
        vision.reset(mtmd_init_from_file(vision_path, language.get(), vision_params));
        if (!vision || !mtmd_support_vision(vision.get())) throw std::runtime_error("Cannot load Qwen3-VL vision weights");
    }

    std::string check(const std::vector<uint8_t> & rgb, int width, int height) const {
        auto params = llama_context_default_params();
        params.n_ctx = context_size;
        params.n_batch = batch_size;
        params.n_ubatch = batch_size;
        params.n_threads = threads;
        params.n_threads_batch = threads;
        owned<llama_context, llama_free> ctx{llama_init_from_model(language.get(), params), llama_free};
        if (!ctx) throw std::runtime_error("Cannot allocate leaf gate context");

        owned<mtmd_bitmap, mtmd_bitmap_free> image{mtmd_bitmap_init(width, height, rgb.data()), mtmd_bitmap_free};
        owned<mtmd_input_chunks, mtmd_input_chunks_free> chunks{mtmd_input_chunks_init(), mtmd_input_chunks_free};
        if (!image || !chunks) throw std::runtime_error("Cannot allocate leaf image tokens");
        const mtmd_bitmap * images[] = {image.get()};
        const std::string prompt = std::string("<|im_start|>user\n") + mtmd_default_marker() +
            "\nIs there a plant leaf in this image? Answer with only yes or no.<|im_end|>\n<|im_start|>assistant\n";
        const mtmd_input_text input{prompt.c_str(), prompt.size(), true, true};
        if (const int tokenized = mtmd_tokenize(vision.get(), chunks.get(), &input, images, 1); tokenized != 0) {
            throw std::runtime_error("Cannot encode leaf gate prompt or image: " + std::to_string(tokenized));
        }
        llama_pos n_past = 0;
        if (mtmd_helper_eval_chunks(vision.get(), ctx.get(), chunks.get(), 0, 0, batch_size, true, &n_past) != 0) {
            throw std::runtime_error("Qwen3-VL image or prompt inference failed");
        }
        auto vocab = llama_model_get_vocab(language.get());
        owned<llama_sampler, llama_sampler_free> sampler{llama_sampler_init_greedy(), llama_sampler_free};
        if (!sampler) throw std::runtime_error("Cannot allocate leaf gate sampler");
        owned<llama_batch_ext, llama_batch_ext_free> batch{llama_batch_ext_init(ctx.get()), llama_batch_ext_free};
        if (!batch) throw std::runtime_error("Cannot allocate leaf gate token batch");
        std::string answer;
        for (int i = 0; i < max_new_tokens; ++i) {
            auto token = llama_sampler_sample(sampler.get(), ctx.get(), -1);
            if (llama_vocab_is_eog(vocab, token)) return answer;
            char piece[128];
            const int bytes = llama_token_to_piece(vocab, token, piece, sizeof(piece), 0, false);
            if (bytes <= 0) return {};
            for (int j = 0; j < bytes; ++j) {
                const auto c = static_cast<unsigned char>(piece[j]);
                if ((c < 32 && c != '\n' && c != '\r' && c != '\t') || c > 126) return {};
            }
            answer.append(piece, static_cast<size_t>(bytes));
            if (i + 1 < max_new_tokens) {
                llama_batch_ext_clear(batch.get());
                const int index = llama_batch_ext_add_token(batch.get(), 0, token);
                if (index < 0 || !llama_batch_ext_set_pos(batch.get(), index, &n_past) ||
                    !llama_batch_ext_set_output_logits(batch.get(), index, true) ||
                    llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                    throw std::runtime_error("Qwen3-VL answer inference failed");
                }
                ++n_past;
            }
        }
        // Never accept a truncated free-form answer, even if it begins with Yes or No.
        return {};
    }
};

struct JniChars {
    JNIEnv * env;
    jstring value;
    const char * chars;
    JniChars(JNIEnv * e, jstring v) : env(e), value(v), chars(v ? e->GetStringUTFChars(v, nullptr) : nullptr) {}
    ~JniChars() { if (chars) env->ReleaseStringUTFChars(value, chars); }
};

void java_failure(JNIEnv * env, const char * message) {
    if (env->ExceptionCheck()) return;
    jclass exception = env->FindClass("java/lang/IllegalStateException");
    if (exception) env->ThrowNew(exception, message);
}
} // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_wkylnj_plantdoctor_inference_LeafGateNative_open(
        JNIEnv * env, jobject, jstring language, jstring vision, jint threads) {
    try {
        JniChars language_path(env, language);
        if (!language_path.chars) throw std::runtime_error("Language model path is unavailable");
        JniChars vision_path(env, vision);
        if (!vision_path.chars) throw std::runtime_error("Vision model path is unavailable");
        if (threads < 1 || threads > 4) throw std::runtime_error("Invalid thread count");
        auto gate = std::make_unique<Gate>(language_path.chars, vision_path.chars, threads);
        return static_cast<jlong>(reinterpret_cast<intptr_t>(gate.release()));
    } catch (const std::exception & failure) {
        java_failure(env, failure.what());
        return 0;
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_wkylnj_plantdoctor_inference_LeafGateNative_judge(
        JNIEnv * env, jobject, jlong handle, jbyteArray bytes, jint width, jint height) {
    try {
        if (!handle || !bytes || width < 32 || height < 32 || width > max_edge || height > max_edge ||
            env->GetArrayLength(bytes) != width * height * 3) {
            throw std::runtime_error("Invalid leaf gate image dimensions");
        }
        std::vector<uint8_t> rgb(width * height * 3);
        env->GetByteArrayRegion(bytes, 0, static_cast<jsize>(rgb.size()), reinterpret_cast<jbyte *>(rgb.data()));
        if (env->ExceptionCheck()) return nullptr;
        auto gate = reinterpret_cast<Gate *>(static_cast<intptr_t>(handle));
        const auto answer = gate->check(rgb, width, height);
        return env->NewStringUTF(answer.c_str());
    } catch (const std::exception & failure) {
        java_failure(env, failure.what());
        return nullptr;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_wkylnj_plantdoctor_inference_LeafGateNative_close(JNIEnv *, jobject, jlong handle) {
    delete reinterpret_cast<Gate *>(static_cast<intptr_t>(handle));
}
