# Derived from google/gemma-2-2b / Gemma2ForCausalLM config.
# Validate with scripts/convert_gemma2_hf_to_torch_dist.sh before production
# because Miles relies on Megatron-Bridge support for this architecture.
MODEL_ARGS=(
  --swiglu
  --num-layers 26
  --hidden-size 2304
  --ffn-hidden-size 9216
  --num-attention-heads 8
  --kv-channels 256
  --use-rotary-position-embeddings
  --disable-bias-linear
  --normalization RMSNorm
  --norm-epsilon 1e-6
  --rotary-base 10000
  --group-query-attention
  --num-query-groups 4
  --vocab-size 256000
)
