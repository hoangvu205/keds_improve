[hugging face repo](https://huggingface.co/datasets/hoangvu205/data-keds) include database files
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
   
#run evaluation
.venv\Scripts\python.exe src\eval_retrieval.py `
  --eval-mode cirr `
  --model ViT-L/14 `
  --resume D:\linh_tinh\epoch_20.pt `
  --batch-size 2 `
  --workers 0 `
  --gpu 0 `
  --precision fp32 `
  --logs D:\code\keds\logs `
  --name cirr_val_ep20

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
