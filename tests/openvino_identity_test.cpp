#include "llama_dart_openvino_identity.h"

#include <iostream>
#include <stdexcept>
#include <string>

using namespace llamadart_openvino;

void check(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

int main() {
    try {
        const std::string prefix = "llamadart-native-build/1;";
        const std::string fields =
            "owner=a+dirty.ab;llama.cpp=b;ggml=c;patches=d;target=x;"
            "config=Release;compiler=GCC;backends=cpu,vulkan;options=e";
        const std::string original = prefix + fields;
        check(identity_mismatch(original.c_str(), original.c_str()).empty(), "same identities");
        check(identity_mismatch(nullptr, original.c_str()) == "core identity", "null core");
        check(identity_mismatch(original.c_str(), "") == "module identity", "empty module");
        check(identity_mismatch(original.c_str(), fields.c_str()) == "module identity", "wrong format");
        check(identity_mismatch(original.c_str(), (original + ";owner=a").c_str()) ==
              "module identity", "duplicate key");
        check(identity_mismatch(original.c_str(), (prefix + fields.substr(fields.find(';') + 1)).c_str()) ==
              "owner", "missing owner");

        for (const auto & field : {
                 "owner", "llama.cpp", "ggml", "patches", "target",
                 "config", "compiler", "backends", "options"}) {
            const std::string expected =
                std::string(";config;compiler;backends;options;").find(
                    std::string(";") + field + ";") == std::string::npos ? field : "";
            auto mutated = original;
            const auto value = mutated.find(std::string(field) + "=") + std::string(field).size() + 1;
            mutated[value] = 'z';
            check(identity_mismatch(original.c_str(), mutated.c_str()) == expected, field);
        }
        auto dirty = original;
        dirty.replace(dirty.find("dirty.ab"), 8, "dirty.ac");
        check(identity_mismatch(original.c_str(), dirty.c_str()) == "owner", "different dirty digest");

        const layout core{336, 128, 120, 112, 64, 64};
        check(layout_matches(core, core), "same layout");
        check(!layout_matches(core, {336, 128, 120, 112, 64, 128}), "max name");
        check(!layout_matches(core, {328, 128, 120, 112, 64, 64}), "tensor");
        check(!layout_matches(core, {336, 128, 120, 112, 56, 64}), "buffer type");
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
