import os
# os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
#
# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel, CLIPProcessor, CLIPModel
from PIL import Image
import json
import numpy as np

from torch.utils.data import random_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')


# 配置参数
CONFIG = {
    'max_len': 128,
    'max_nodes': 50,
    'hidden_dim': 256,
    'num_classes': 2,
    'batch_size': 16,
    'lr': 1e-4,
    'epochs': 30,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu'
}


class RumorDataset(Dataset):
    def __init__(self, json_file, config):
        with open(json_file, 'r', encoding='utf-8') as f:
            self.data = json.load(f)

        self.config = config
        self.bert_tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]


        full_text = item['content'] + " " + " ".join(item['comments'][:3])
        bert_inputs = self.bert_tokenizer(
            full_text, padding='max_length', truncation=True,
            max_length=self.config['max_len'], return_tensors="pt"
        )


        clip_text_inputs = self.clip_processor(
            text=[item['content'][:70]], padding="max_length",
            truncation=True, max_length=77, return_tensors="pt"
        )


        try:
            image = Image.open(item['image_path']).convert('RGB')
            clip_img_inputs = self.clip_processor(images=image, return_tensors="pt")
            pixel_values = clip_img_inputs['pixel_values'].squeeze(0)
        except:

            pixel_values = torch.zeros((3, 224, 224))


        max_n = self.config['max_nodes']
        adj = torch.zeros((max_n, max_n))


        edges = item['propagation_graph']


        node_map = {item['root_user_id']: 0}
        current_idx = 1

        for src, tgt, time in edges:
            if current_idx >= max_n: break

            if src not in node_map and current_idx < max_n:
                node_map[src] = current_idx
                current_idx += 1
            if tgt not in node_map and current_idx < max_n:
                node_map[tgt] = current_idx
                current_idx += 1

            if src in node_map and tgt in node_map:
                i, j = node_map[src], node_map[tgt]
                adj[i, j] = 1
                adj[j, i] = 1

        return {
            'bert_ids': bert_inputs['input_ids'].squeeze(0),
            'bert_mask': bert_inputs['attention_mask'].squeeze(0),
            'clip_text_ids': clip_text_inputs['input_ids'].squeeze(0),
            'pixel_values': pixel_values,
            'adj': adj,
            'label': torch.tensor(item['label'], dtype=torch.long)
        }


class SimpleGCN(nn.Module):
    def __init__(self, in_features, hidden_features, out_features):
        super(SimpleGCN, self).__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.relu = nn.ReLU()

    def forward(self, x, adj):
        # X: [Batch, Nodes, Features]
        # Adj: [Batch, Nodes, Nodes]

        # Layer 1: A * X * W1
        x = torch.bmm(adj, x)
        x = self.fc1(x)
        x = self.relu(x)

        # Layer 2: A * X * W2
        x = torch.bmm(adj, x)
        x = self.fc2(x)

        # Mean Pooling:  [Batch, Out_Features]

        return x  # return shape [Batch, Nodes, Out_Features]


class CoAttentionLayer(nn.Module):
    def __init__(self, embed_dim, num_heads=4):
        super(CoAttentionLayer, self).__init__()
        # Multihead Attention: Query comes from Modality A, Key/Value from Modality B
        self.mha = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.ReLU(),
            nn.Linear(embed_dim * 2, embed_dim)
        )

    def forward(self, query_modality, key_value_modality):
        # query_modality: [Batch, Seq_len_A, Dim]
        # key_value_modality: [Batch, Seq_len_B, Dim]

        attn_out, _ = self.mha(query=query_modality, key=key_value_modality, value=key_value_modality)

        # Residual + Norm
        x = self.norm(query_modality + attn_out)

        # FFN + Residual
        x = x + self.ffn(x)
        return x  # Returns enhanced Query Modality features


class RumorDetectionModel(nn.Module):
    def __init__(self, config):
        super(RumorDetectionModel, self).__init__()

        common_dim = config['hidden_dim']

        # --- Feature Extractors ---
        # 1. BERT
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        self.bert_proj = nn.Linear(768, common_dim)  # Project BERT to Common Dim

        # 2. CLIP (Image & Text)
        self.clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        # CLIP visual/text output is 512 dim
        self.clip_img_proj = nn.Linear(512, common_dim)
        self.clip_txt_proj = nn.Linear(512, common_dim)

        # 3. Graph (GCN)
        self.node_embedding = nn.Embedding(config['max_nodes'], 128)
        self.gcn = SimpleGCN(128, 128, common_dim)

        # --- Multi-modal Feature Fusion (The 4 Co-Attention Branches) ---


        self.co_attn_vt = CoAttentionLayer(common_dim)  # Visual-Textual
        self.co_attn_tt = CoAttentionLayer(common_dim)  # Textual-Textual
        self.co_attn_vg = CoAttentionLayer(common_dim)  # Visual-Graph
        self.co_attn_gt = CoAttentionLayer(common_dim)  # Graph-Textual

        # --- Classification ---

        self.classifier = nn.Sequential(
            nn.Linear(common_dim * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, config['num_classes'])
        )

    def forward(self, bert_ids, bert_mask, clip_text_ids, pixel_values, adj):
        batch_size = bert_ids.size(0)

        # 1. Extract Features
        # BERT Text Features (Sequence) -> [B, Seq, 768]
        bert_out = self.bert(input_ids=bert_ids, attention_mask=bert_mask).last_hidden_state
        feat_bert = self.bert_proj(bert_out)

        # CLIP Text Features (Pooled or Seq) -> Let's use Pooled [B, 1, 512] for simplicity in Co-Attn
        clip_txt_out = self.clip.get_text_features(input_ids=clip_text_ids)
        feat_clip_txt = self.clip_txt_proj(clip_txt_out).unsqueeze(1)  # [B, 1, Dim]

        # CLIP Image Features -> [B, 1, 512]
        clip_img_out = self.clip.get_image_features(pixel_values=pixel_values)
        feat_clip_img = self.clip_img_proj(clip_img_out).unsqueeze(1)  # [B, 1, Dim]

        # Graph Features -> [B, Nodes, Dim]
        nodes = torch.arange(adj.size(1), device=adj.device).expand(batch_size, -1)
        node_feats = self.node_embedding(nodes)
        feat_graph = self.gcn(node_feats, adj)  # [B, Nodes, Dim]

        # 2. Co-Attention Fusion (Applying the 4 blocks)

        # A. Visual-Textual Co-Attention (Image attends to BERT Text)
        # Query: Image, Key/Val: BERT
        out_vt = self.co_attn_vt(feat_clip_img, feat_bert)  # -> [B, 1, Dim]

        # B. Textual-Textual Co-Attention (BERT attends to CLIP Text)
        # Query: BERT, Key/Val: CLIP Text
        out_tt = self.co_attn_tt(feat_bert, feat_clip_txt)  # -> [B, Seq, Dim]
        out_tt = torch.mean(out_tt, dim=1, keepdim=True)  # -> [B, 1, Dim] Pooling

        # C. Visual-Graph Co-Attention (Image attends to Graph Nodes)
        out_vg = self.co_attn_vg(feat_clip_img, feat_graph)  # -> [B, 1, Dim]

        # D. Graph-Textual Co-Attention (Graph Nodes attend to BERT Text)
        out_gt = self.co_attn_gt(feat_graph, feat_bert)  # -> [B, Nodes, Dim]
        out_gt = torch.mean(out_gt, dim=1, keepdim=True)  # -> [B, 1, Dim] Pooling

        # 3. Concatenation
        # [B, 1, Dim*4] -> [B, Dim*4]
        combined = torch.cat([out_vt, out_tt, out_vg, out_gt], dim=-1).squeeze(1)

        # 4. Classification
        logits = self.classifier(combined)

        return logits



def evaluate(model, dataloader, device):
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():

        for batch in dataloader:
            bert_ids = batch['bert_ids'].to(device)
            bert_mask = batch['bert_mask'].to(device)
            clip_text_ids = batch['clip_text_ids'].to(device)
            pixel_values = batch['pixel_values'].to(device)
            adj = batch['adj'].to(device)
            labels = batch['label'].to(device)

            logits = model(bert_ids, bert_mask, clip_text_ids, pixel_values, adj)
            loss = criterion(logits, labels)
            total_loss += loss.item()

            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    acc = accuracy_score(all_labels, all_preds)

    prec = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    rec = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

    return avg_loss, acc, prec, rec, f1


def train_model():
    full_dataset = RumorDataset('data.json', CONFIG)

    train_size = int(0.8 * len(full_dataset))
    test_size = len(full_dataset) - train_size
    train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size])


    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=0)

    model = RumorDetectionModel(CONFIG).to(CONFIG['device'])

    for param in model.bert.parameters(): param.requires_grad = False
    for param in model.clip.parameters(): param.requires_grad = False

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=CONFIG['lr'])
    criterion = nn.CrossEntropyLoss()


    train_losses = []

    for epoch in range(CONFIG['epochs']):
        model.train()
        total_loss = 0
        train_preds, train_labels = [], []

        print(f"\n=== Epoch {epoch + 1}/{CONFIG['epochs']} 开始 ===")

        for batch_idx, batch in enumerate(train_loader):
            bert_ids = batch['bert_ids'].to(CONFIG['device'])
            bert_mask = batch['bert_mask'].to(CONFIG['device'])
            clip_text_ids = batch['clip_text_ids'].to(CONFIG['device'])
            pixel_values = batch['pixel_values'].to(CONFIG['device'])
            adj = batch['adj'].to(CONFIG['device'])
            labels = batch['label'].to(CONFIG['device'])

            optimizer.zero_grad()
            logits = model(bert_ids, bert_mask, clip_text_ids, pixel_values, adj)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            train_preds.extend(preds.cpu().numpy())
            train_labels.extend(labels.cpu().numpy())

        epoch_loss = total_loss / len(train_loader)
        train_losses.append(epoch_loss)

        print(f"--- Epoch {epoch + 1} Result ---")
        train_loss,train_acc,train_prec,train_rec,train_f1=evaluate(model,train_loader,CONFIG['device'])
        print(f"Train Loss:{train_loss:.4f} | Train Acc: {train_acc:.4f} | Train F1: {train_f1:.4f}")
        #print(f"Loss: {epoch_loss:.4f}")


    plt.figure(figsize=(8, 6))
    plt.plot(range(1, CONFIG['epochs'] + 1), train_losses, marker='o', label='Train Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Curve')
    plt.legend()
    plt.grid()
    plt.savefig('training_loss_curve.png')



    test_loss, test_acc, test_prec, test_rec, test_f1 = evaluate(model, test_loader, CONFIG['device'])
    print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f} | Test F1: {test_f1:.4f}")

    torch.save(model.state_dict(), 'rumor_model_final.pth')




if __name__ == "__main__":

    if os.path.exists('your file'):
        train_model()
    else:
        print("!!! Error  !!!")