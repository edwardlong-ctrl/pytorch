#ifndef AOTI_TORCH_SHIM_SYMBOL_PREFIX_H
#define AOTI_TORCH_SHIM_SYMBOL_PREFIX_H

// Optional private-namespace layer for the aoti_torch_* C-ABI shims. A
// generated AOTInductor model normally imports the extern "C" aoti_torch_*
// symbols and binds them, at load, to whatever provides them -- normally
// libtorch (over at::Tensor). A backend that ships its OWN shim implementations
// over a different tensor type (e.g. ExecuTorch's SlimTensor) cannot coexist
// with libtorch in one process: both export the identical aoti_torch_* names,
// so the model binds by ELF load order and a SlimTensor* can be read as an
// at::Tensor* -> crash. When the model AND that backend's shim library are both
// compiled with -DAOTI_SHIM_SYMBOL_PREFIX=<prefix> this header renames every
// referenced aoti_torch_* token to <prefix>aoti_torch_*, giving the backend a
// private, disjoint shim ABI while libtorch keeps the unprefixed names. With
// the define unset (the default), this header expands to nothing and not a
// single token changes. The list below is the set of aoti_torch_* shims a
// generated model may import that must be given the private prefix. When the
// prefix is set, each listed token is renamed to <prefix>aoti_torch_* on the
// model's import side (and, for the shims the backend actually implements, on
// the backend's export side too), so the model binds to the backend's shim
// (e.g. ExecuTorch's SlimTensor shims) and never to libtorch. This list must be
// a SUPERSET of the shims the backend implements. A listed token the backend
// does NOT implement is still renamed, so the model's reference becomes an
// unresolved <prefix>aoti_torch_* symbol -- a loud link or load error --
// instead of silently binding to libtorch's at::Tensor shim and reading the
// backend's tensor handle as an at::Tensor* (a latent crash / memory
// corruption). Omitting an imported token here is exactly that silent-bind
// hazard, so err on the side of listing a symbol even when no backend
// implements it yet.

#ifdef AOTI_SHIM_SYMBOL_PREFIX
#define AOTI_SHIM_CONCAT2_(a, b) a##b
#define AOTI_SHIM_CONCAT_(a, b) AOTI_SHIM_CONCAT2_(a, b)
#define AOTI_SHIM_RENAME_(name) AOTI_SHIM_CONCAT_(AOTI_SHIM_SYMBOL_PREFIX, name)

#define aoti_torch__alloc_from_pool \
  AOTI_SHIM_RENAME_(aoti_torch__alloc_from_pool)
#define aoti_torch_as_strided AOTI_SHIM_RENAME_(aoti_torch_as_strided)
#define aoti_torch_assign_tensors_out \
  AOTI_SHIM_RENAME_(aoti_torch_assign_tensors_out)
#define aoti_torch_check AOTI_SHIM_RENAME_(aoti_torch_check)
#define aoti_torch_clone AOTI_SHIM_RENAME_(aoti_torch_clone)
#define aoti_torch_clone_preserve_strides \
  AOTI_SHIM_RENAME_(aoti_torch_clone_preserve_strides)
#define aoti_torch_copy_ AOTI_SHIM_RENAME_(aoti_torch_copy_)
#define aoti_torch_create_cuda_guard \
  AOTI_SHIM_RENAME_(aoti_torch_create_cuda_guard)
#define aoti_torch_create_cuda_stream_guard \
  AOTI_SHIM_RENAME_(aoti_torch_create_cuda_stream_guard)
#define aoti_torch_create_tensor_from_blob \
  AOTI_SHIM_RENAME_(aoti_torch_create_tensor_from_blob)
#define aoti_torch_create_tensor_from_blob_v2 \
  AOTI_SHIM_RENAME_(aoti_torch_create_tensor_from_blob_v2)
#define aoti_torch_cuda_guard_set_index \
  AOTI_SHIM_RENAME_(aoti_torch_cuda_guard_set_index)
#define aoti_torch_cuda_int4_plain_mm \
  AOTI_SHIM_RENAME_(aoti_torch_cuda_int4_plain_mm)
#define aoti_torch_cuda_int5_plain_mm \
  AOTI_SHIM_RENAME_(aoti_torch_cuda_int5_plain_mm)
#define aoti_torch_cuda_int6_plain_mm \
  AOTI_SHIM_RENAME_(aoti_torch_cuda_int6_plain_mm)
#define aoti_torch_cuda_int8_plain_mm \
  AOTI_SHIM_RENAME_(aoti_torch_cuda_int8_plain_mm)
#define aoti_torch_cuda_rand AOTI_SHIM_RENAME_(aoti_torch_cuda_rand)
#define aoti_torch_cuda_randint_low_out \
  AOTI_SHIM_RENAME_(aoti_torch_cuda_randint_low_out)
#define aoti_torch_cuda_sort_stable \
  AOTI_SHIM_RENAME_(aoti_torch_cuda_sort_stable)
#define aoti_torch_cuda_view_dtype AOTI_SHIM_RENAME_(aoti_torch_cuda_view_dtype)
#define aoti_torch_cuda__weight_int4pack_mm \
  AOTI_SHIM_RENAME_(aoti_torch_cuda__weight_int4pack_mm)
#define aoti_torch_delete_cuda_guard \
  AOTI_SHIM_RENAME_(aoti_torch_delete_cuda_guard)
#define aoti_torch_delete_cuda_stream_guard \
  AOTI_SHIM_RENAME_(aoti_torch_delete_cuda_stream_guard)
#define aoti_torch_delete_tensor_object \
  AOTI_SHIM_RENAME_(aoti_torch_delete_tensor_object)
#define aoti_torch_device_type_cpu AOTI_SHIM_RENAME_(aoti_torch_device_type_cpu)
#define aoti_torch_device_type_cuda \
  AOTI_SHIM_RENAME_(aoti_torch_device_type_cuda)
#define aoti_torch_dtype_bfloat16 AOTI_SHIM_RENAME_(aoti_torch_dtype_bfloat16)
#define aoti_torch_dtype_bool AOTI_SHIM_RENAME_(aoti_torch_dtype_bool)
#define aoti_torch_dtype_float16 AOTI_SHIM_RENAME_(aoti_torch_dtype_float16)
#define aoti_torch_dtype_float32 AOTI_SHIM_RENAME_(aoti_torch_dtype_float32)
#define aoti_torch_dtype_int16 AOTI_SHIM_RENAME_(aoti_torch_dtype_int16)
#define aoti_torch_dtype_int32 AOTI_SHIM_RENAME_(aoti_torch_dtype_int32)
#define aoti_torch_dtype_int64 AOTI_SHIM_RENAME_(aoti_torch_dtype_int64)
#define aoti_torch_dtype_int8 AOTI_SHIM_RENAME_(aoti_torch_dtype_int8)
#define aoti_torch_dtype_uint8 AOTI_SHIM_RENAME_(aoti_torch_dtype_uint8)
#define aoti_torch_empty_strided AOTI_SHIM_RENAME_(aoti_torch_empty_strided)
#define aoti_torch_empty_strided_pinned \
  AOTI_SHIM_RENAME_(aoti_torch_empty_strided_pinned)
#define aoti_torch_get_current_cuda_stream \
  AOTI_SHIM_RENAME_(aoti_torch_get_current_cuda_stream)
#define aoti_torch_get_data_ptr AOTI_SHIM_RENAME_(aoti_torch_get_data_ptr)
#define aoti_torch_get_device_index \
  AOTI_SHIM_RENAME_(aoti_torch_get_device_index)
#define aoti_torch_get_device_type AOTI_SHIM_RENAME_(aoti_torch_get_device_type)
#define aoti_torch_get_dim AOTI_SHIM_RENAME_(aoti_torch_get_dim)
#define aoti_torch_get_dtype AOTI_SHIM_RENAME_(aoti_torch_get_dtype)
#define aoti_torch_get_numel AOTI_SHIM_RENAME_(aoti_torch_get_numel)
#define aoti_torch_get_sizes AOTI_SHIM_RENAME_(aoti_torch_get_sizes)
#define aoti_torch_get_storage_offset \
  AOTI_SHIM_RENAME_(aoti_torch_get_storage_offset)
#define aoti_torch_get_storage_size \
  AOTI_SHIM_RENAME_(aoti_torch_get_storage_size)
#define aoti_torch_get_strides AOTI_SHIM_RENAME_(aoti_torch_get_strides)
#define aoti_torch_grad_mode_is_enabled \
  AOTI_SHIM_RENAME_(aoti_torch_grad_mode_is_enabled)
#define aoti_torch_grad_mode_set_enabled \
  AOTI_SHIM_RENAME_(aoti_torch_grad_mode_set_enabled)
#define aoti_torch_item_bfloat16 AOTI_SHIM_RENAME_(aoti_torch_item_bfloat16)
#define aoti_torch_item_bool AOTI_SHIM_RENAME_(aoti_torch_item_bool)
#define aoti_torch_item_complex64 AOTI_SHIM_RENAME_(aoti_torch_item_complex64)
#define aoti_torch_item_float16 AOTI_SHIM_RENAME_(aoti_torch_item_float16)
#define aoti_torch_item_float32 AOTI_SHIM_RENAME_(aoti_torch_item_float32)
#define aoti_torch_item_float64 AOTI_SHIM_RENAME_(aoti_torch_item_float64)
#define aoti_torch_item_int16 AOTI_SHIM_RENAME_(aoti_torch_item_int16)
#define aoti_torch_item_int32 AOTI_SHIM_RENAME_(aoti_torch_item_int32)
#define aoti_torch_item_int64 AOTI_SHIM_RENAME_(aoti_torch_item_int64)
#define aoti_torch_item_int8 AOTI_SHIM_RENAME_(aoti_torch_item_int8)
#define aoti_torch_item_uint8 AOTI_SHIM_RENAME_(aoti_torch_item_uint8)
#define aoti_torch_layout_strided AOTI_SHIM_RENAME_(aoti_torch_layout_strided)
#define aoti_torch_new_tensor_handle \
  AOTI_SHIM_RENAME_(aoti_torch_new_tensor_handle)
#define aoti_torch__reinterpret_tensor \
  AOTI_SHIM_RENAME_(aoti_torch__reinterpret_tensor)
#define aoti_torch_warn AOTI_SHIM_RENAME_(aoti_torch_warn)
#endif // AOTI_SHIM_SYMBOL_PREFIX

#endif // AOTI_TORCH_SHIM_SYMBOL_PREFIX_H
