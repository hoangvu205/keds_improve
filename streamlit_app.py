import os
import pickle
import shutil
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from model.clip import load
from third_party.open_clip.clip import tokenize
from model.model import IM2TEXT

CHECKPOINT_PATH = Path(r"D:\code\keds\image_branch\checkpoints\epoch_20.pt")
FEATURE_PKL = ROOT / "archive" / "captions_8k_paths.pkl"
OUTPUT_DIR = ROOT / "demo_result_ep20_8k"


def make_html(prompts, query_image, images, path_html):
    html_all = ""
    for i in range(len(prompts)):
        prompt = prompts[i]
        query_image_name = os.path.basename(query_image)
        query_image_local = os.path.join(path_html, "images", query_image_name)
        query_image_local_path = "images/" + query_image_name
        if os.path.abspath(query_image) != os.path.abspath(query_image_local):
            shutil.copy(query_image, query_image_local)
        image_list = images[i]
        html = """<table><tr>"""
        html += """<td><p style="display:inline-block;vertical-align;font-size:20px">%s</p></td>""" % (prompt)
        html += """<td><p style="margin-right: 50px;"><img src="%s" height="100"></p></td>""" % (query_image_local_path)
        for image in image_list:
            image_name = os.path.basename(image)
            image_local = os.path.join(path_html, "images", image_name)
            image_path = "images/" + image_name
            if os.path.abspath(image) != os.path.abspath(image_local):
                shutil.copy(image, image_local)
            html += """<td><img src="%s" height=%s></td>""" % (image_path, 200)
        html += """</tr></table>"""
        html_all += html
    return html_all


def strip_module_prefix(state_dict):
    if next(iter(state_dict.items()))[0].startswith("module"):
        return {k[len("module."):]: v for k, v in state_dict.items()}
    return state_dict


@st.cache_resource(show_spinner=False)
def load_models(checkpoint_path, checkpoint_mtime):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, preprocess_val = load("ViT-L/14", device="cpu", jit=False)
    img2text = IM2TEXT(
        embed_dim=model.embed_dim,
        output_dim=model.token_embedding.weight.shape[1],
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(strip_module_prefix(checkpoint["state_dict"]))
    img2text.load_state_dict(strip_module_prefix(checkpoint["state_dict_img2text"]))
    model.to(device)
    img2text.to(device)
    model.eval()
    img2text.eval()
    return model, img2text, preprocess_val, device, checkpoint.get("epoch")


@st.cache_resource(show_spinner=False)
def get_features(checkpoint_path, checkpoint_mtime, pkl_path, pkl_mtime):
    model, img2text, preprocess_val, device, epoch = load_models(
        checkpoint_path, checkpoint_mtime
    )

    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    paths = [Path(path) for path in data["path"]]
    features = torch.from_numpy(data["feats"]).to(device)

    if len(paths) != features.shape[0]:
        raise ValueError("Số path không khớp số feature.")
    if features.shape[1] != model.embed_dim:
        raise ValueError("Số chiều feature không khớp model.")
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError("Có ảnh trong pkl không tồn tại.")

    features = F.normalize(features, dim=-1)
    return paths, features, model, img2text, preprocess_val, device, epoch


def main():
    st.set_page_config(page_title="KEDS Demo", layout="wide")

    device_label = "cuda" if torch.cuda.is_available() else "cpu"

    st.sidebar.header("Cấu hình")
    st.sidebar.text(f"Checkpoint: {CHECKPOINT_PATH}")
    st.sidebar.text(f"Feature pkl: {FEATURE_PKL}")
    st.sidebar.text(f"Output: {OUTPUT_DIR}")
    st.sidebar.text(f"Device: {device_label}")

    top_k = st.sidebar.number_input(
        "Top-k",
        min_value=1,
        max_value=50,
        value=10,
        step=1,
    )

    st.title("KEDS Demo")
    st.caption("Upload ảnh query, nhập prompt, và tìm ảnh tương tự trong gallery.")

    prompt = st.text_input("Prompt", value="")
    uploaded = st.file_uploader(
        "Ảnh query",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if st.button("Retrieve", type="primary"):
        if not CHECKPOINT_PATH.is_file():
            st.error(f"Không tìm thấy checkpoint: {CHECKPOINT_PATH}")
            st.stop()
        if not FEATURE_PKL.is_file():
            st.error(f"Không tìm thấy feature pkl: {FEATURE_PKL}")
            st.stop()
        if uploaded is None:
            st.warning("Chưa có ảnh query.")
            st.stop()
        if not prompt.strip():
            st.error("Prompt không được rỗng.")
            st.stop()

        id_split = tokenize(["*"])[0][1]
        text = tokenize([prompt])
        if id_split not in text[0]:
            st.error("Prompt phải chứa * để thay bằng đặc trưng ảnh query.")
            st.stop()

        uploaded.seek(0)
        query_image = Image.open(uploaded).convert("RGB")
        st.image(query_image, caption="Ảnh query", width=320)

        with st.spinner("Đang load model và feature gallery..."):
            paths, gallery_features, model, img2text, preprocess_val, device, epoch = get_features(
                str(CHECKPOINT_PATH),
                CHECKPOINT_PATH.stat().st_mtime,
                str(FEATURE_PKL),
                FEATURE_PKL.stat().st_mtime,
            )

        st.caption(f"Checkpoint epoch {epoch} | Gallery {len(paths)} ảnh")

        query_tensor = preprocess_val(query_image).unsqueeze(0).to(device)
        with torch.inference_mode():
            img_feature = model.encode_image(query_tensor)
            query_image_tokens = img2text(img_feature)
            composed_feature = model.encode_text_img_vis(
                text.to(device),
                query_image_tokens,
                split_ind=id_split,
            )
            composed_feature = F.normalize(composed_feature, dim=-1)
            scores = composed_feature @ gallery_features.T

        k = min(int(top_k), len(paths))
        top_scores, top_indices = scores[0].topk(k)
        top_indices = top_indices.tolist()
        top_scores = top_scores.tolist()
        top_paths = [paths[i] for i in top_indices]

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        images_dir = OUTPUT_DIR / "images"
        if images_dir.exists():
            shutil.rmtree(images_dir)
        images_dir.mkdir(parents=True, exist_ok=True)

        query_path = OUTPUT_DIR / "query.jpg"
        query_image.save(query_path, quality=95)

        html = make_html(
            [prompt],
            str(query_path),
            [[str(path) for path in top_paths]],
            str(OUTPUT_DIR),
        )
        index_path = OUTPUT_DIR / "index.html"
        index_path.write_text(html, encoding="utf-8")

        st.success(f"Đã lưu kết quả: {index_path}")

        columns = st.columns(min(5, k))
        for rank, (path, score) in enumerate(zip(top_paths, top_scores), start=1):
            with columns[(rank - 1) % len(columns)]:
                st.image(str(path), use_container_width=True)
                st.caption(f"{rank}. {path.name}")
                st.text(f"Score: {score:.4f}")


if __name__ == "__main__":
    main()
