imgs : https://drive.google.com/drive/folders/1xYEo1qVyQ2bgWtYLfrKfM1LSEawn2oSw?usp=drive_link
logs :https://drive.google.com/drive/folders/180jbkH8LQgAyz0y_MSeaiYEgoNcTMrEw?usp=sharing
home : https://drive.google.com/drive/folders/1IoBJPupIGQ08B4gp-598QeGOgxU9Nc3V?usp=drive_link

$env:KEDS_HOME=D:\code\keds\cc3m_holdout5k_precomputed\keds_data_holdout5k\home;
$env:KEDS_DATA_ROOT=D:\code\keds\data;
$env:PYTHONUNBUFFERED=1;
$env:PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True;

python src/demo.py `                        
   --model ViT-L/14 `                                  
   --openai-pretrained `
   --resume D:\code\keds\image_branch\checkpoints\epoch_20.pt `
   --retrieval-data D:\code\keds\archive\captions_8k_paths.csv `
   --csv-img-key image `
   --csv-caption-key caption `
   --csv-separator "," `
   --query_file D:\code\keds\data\test.jpg `
   --prompts "* running" `
   --demo-out D:\code\keds\demo_result_ep20_8k `
   --batch-size 4 `
   --workers 0 `
   --gpu 0 `
   --logs D:\code\keds\logs `
   --name demo_epoch20_8k
1. Train
CLI theo src/main.py hiện tại:
cd /d D:\code\keds
$env:KEDS_HOME=D:\keds_data_holdout5k\home
set KEDS_DATA_ROOT=D:\code\keds\data
set PYTHONUNBUFFERED=1
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

2. Demo
Demo chạy trên 100 ảnh trong data/captions.csv, không dùng DB 5k.
cd /d D:\code\keds
set KEDS_DATA_ROOT=D:\code\keds\data
set PYTHONUNBUFFERED=1
python src/demo.py `
   --model ViT-L/14 `
   --openai-pretrained `
   --resume D:\code\keds\image_branch\checkpoints\epoch_20.pt `
   --retrieval-data D:\code\keds\data\captions.csv `
   --csv-img-key image `
   --csv-caption-key caption `
   --csv-separator "," `
   --query_file D:\code\keds\data\test.jpg `
   --prompts "* eating" `
   --demo-out D:\code\keds\demo_result_ep20 `
   --batch-size 4 `
   --workers 0 `
   --gpu 0 `
   --logs D:\code\keds\logs `
   --name demo_epoch20
Nếu demo dùng lại cache cũ sai, xóa D:\code\keds\data\captions.pkl trước khi chạy.
3. Evaluation CIRR
cd /d D:\code\keds
set KEDS_HOME=D:\new_home\home
set KEDS_DATA_ROOT=D:\code\keds\data
set PYTHONUNBUFFERED=1
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

.venv\Scripts\python.exe src\eval_retrieval.py ^
  --eval-mode cirr `
  --model ViT-L/14 `
  --resume D:\linh_tinh\epoch_20.pt `
  --batch-size 2 `
  --workers 0 `
  --gpu 0 `
  --precision fp32 `
  --logs D:\code\keds\logs `
  --name cirr_val_ep20
Lưu ý quan trọng:
- src/eval_utils.py hiện hard-code for j in [20], tức là load:
- image_branch/checkpoints/epoch_20.pt
- text_branch/checkpoints/epoch_20.pt
- Hiện local chỉ có epoch_19.pt ở hai branch. Thiếu epoch_20 thì eval sẽ fail.
- --resume chỉ là checkpoint nền ban đầu; metric cuối lấy từ hai branch checkpoint ở trên.
- DB 5k phải nằm ở KEDS_HOME với đủ 3 file:
- cc_image_databases.pt
- cc_text_databases.pt
- database_names.txt
- Nếu OOM, giảm --batch-size xuống 1.
#run web demo
.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
eval
$env:KEDS_HOME = "D:\code\keds\cc3m_holdout5k_precomputed\keds_data_holdout5k\home";$env:KEDS_DATA_ROOT="D:\code\keds\data";
python src/eval_retrieval.py `
   --openai-pretrained `
   --resume D:\down\epoch_20_txt_branch.pt `
   --eval-mode cirr `
   --gpu 0 `
   --model ViT-L/14 `
   --batch-size 2 `
   --workers 0 `
   --precision amp `