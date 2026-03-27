# accelerate launch --num_processes 4 train_router_sft.py \
#   --train_file processed/router_train.jsonl \
#   --eval_file processed/router_eval.jsonl \
#   --model_name_or_path Qwen/Qwen2.5-3B-Instruct \
#   --output_dir outputs/router-qwen2p5-3b \
#   --per_device_train_batch_size 1 \
#   --per_device_eval_batch_size 1 \
#   --gradient_accumulation_steps 8 \
#   --learning_rate 2e-5 \
#   --num_train_epochs 3 \
#   --lr_scheduler_type cosine \
#   --warmup_ratio 0.03 \
#   --weight_decay 0.01 \
#   --logging_steps 10 \
#   --evaluation_strategy steps \
#   --eval_steps 200 \
#   --save_strategy steps \
#   --save_steps 200 \
#   --bf16 True \
#   --gradient_checkpointing True \
#   --do_train --do_eval

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch --config_file config/8gpu_step2.yaml train_router_thinking_sft.py