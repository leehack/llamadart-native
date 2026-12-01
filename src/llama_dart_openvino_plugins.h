#pragma once

inline constexpr char llama_dart_openvino_plugins_xml[] = R"xml(<ie><plugins>
<plugin name="NPU" location="libopenvino_intel_npu_plugin.so"/>
<plugin name="CPU" location="libopenvino_intel_cpu_plugin.so"/>
<plugin name="GPU" location="libopenvino_intel_gpu_plugin.so"/>
<plugin name="AUTO" location="libopenvino_auto_plugin.so"/>
<plugin name="MULTI" location="libopenvino_auto_plugin.so"/>
<plugin name="HETERO" location="libopenvino_hetero_plugin.so"/>
<plugin name="BATCH" location="libopenvino_auto_batch_plugin.so"/>
</plugins></ie>
)xml";
