base_dir="./eval_robust_dir"
mkdir -p ${base_dir}

CUDA_VISIBLE_DEVICES=1 \
torchrun  \
    --standalone    \
    --nnodes=1     \
    --nproc_per_node=1 \
./test_robust.py \
    --model MAMQ \
    --world_size 1 \
    --test_data_path "" \
    --checkpoint_path "" \
    --test_batch_size 1 \
    --image_size 512 \
    --if_resizing \
    --edge_mask_width 7 \
    --output_dir ${base_dir}/ \
    --log_dir ${base_dir}/ \
2> ${base_dir}/error.log 1>${base_dir}/logs.log