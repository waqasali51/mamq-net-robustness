base_dir="./eval_dir_net"
mkdir -p ${base_dir}

CUDA_VISIBLE_DEVICES=0 \
torchrun  \
    --standalone    \
    --nnodes=1     \
    --nproc_per_node=1 \
./test_complexity.py \
    --model MAMQ \
    --edge_mask_width 7 \
    --test_batch_size 1 \
    --image_size 512 \
    --if_resizing \
2> ${base_dir}/error.log 1>${base_dir}/logs.log