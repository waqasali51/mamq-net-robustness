base_dir="./log/test"
mkdir -p ${base_dir}

CUDA_VISIBLE_DEVICES=0 \
torchrun  \
    --standalone    \
    --nnodes=1     \
    --nproc_per_node=1 \
./test.py \
    --model MAMQ \
    --world_size 1 \
    --test_data_json "./test_datasets.json" \
    --checkpoint_path "" \
    --test_batch_size 4 \
    --image_size 512 \
    --edge_mask_width 7 \
    --if_resizing \
    --output_dir ${base_dir}/ \
    --log_dir ${base_dir}/ \
2> ${base_dir}/error.log 1>${base_dir}/logs.log