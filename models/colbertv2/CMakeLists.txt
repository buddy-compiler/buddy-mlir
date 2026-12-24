include(${CMAKE_SOURCE_DIR}/tools/buddy-codegen/cmake/buddy_model.cmake)

set(BUDDY_COLBERTV2_SPEC "${CMAKE_CURRENT_SOURCE_DIR}/specs/f32.json"
    CACHE FILEPATH "ColBERTv2 variant spec")
set(BUDDY_COLBERTV2_MODEL_PATH "" CACHE PATH "Local ColBERTv2.0 snapshot")
file(READ "${BUDDY_COLBERTV2_SPEC}" spec_json)
string(JSON threads GET "${spec_json}" num_threads)
set(snapshot "${BUDDY_COLBERTV2_MODEL_PATH}")

buddy_add_model(
  NAME colbertv2
  MODEL_KIND single_forward
  SPEC "${BUDDY_COLBERTV2_SPEC}"
  RUNNER_HDR include/buddy/runtime/models/ColBERTv2Runner.h
  RUNNER_SRC ColBERTv2Runner.cpp
  RUNNER_PLUGIN_SRC ColBERTv2RunnerPlugin.cpp
  NUM_THREADS "${threads}"
  LOCAL_MODEL "${snapshot}"
  LOCAL_MODEL_ENV BUDDY_LOCAL_MODEL_PATH
  IMPORT_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/codegen/import_colbertv2.py"
  MANIFEST_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/codegen/gen_colbertv2_manifest.py"
  LOWER_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/codegen/lower_to_obj.sh"
  LOWER_ENV "BUDDY_COLBERTV2_SPEC=${BUDDY_COLBERTV2_SPEC}"
  IMPORT_ABI arg0.layout.json
  IMPORT_DEPS "${BUDDY_CODEGEN_DIR}/gen_config.py"
              "${CMAKE_SOURCE_DIR}/frontend/Python/graph/transform/pack_decode_weights.py"
              "${snapshot}/config.json" "${snapshot}/artifact.metadata"
              "${snapshot}/model.safetensors" "${snapshot}/tokenizer.json"
  IMPORT_PAYLOADS colbert_tokenizer.json
  MODEL_SO_NAME colbertv2_model.so
)

# Keep the private tokenizer available alongside the installed runner source.
install(FILES ColBERTv2Tokenizer.h
  DESTINATION include/buddy-mlir/buddy/runtime/models/
  COMPONENT buddy_runtime)
