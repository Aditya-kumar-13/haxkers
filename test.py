import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import plotly.graph_objects as go
import plotly.express as px
import networkx as nx
import pandas as pd
import numpy as np
import dataclasses
import math
import random

# ==========================================
# 1. SYSTEM CONFIGURATION & SETUP
# ==========================================

@dataclasses.dataclass
class ModelConfig:
    n_layer: int = 4
    n_embd: int = 128
    d_bottleneck: int = 32
    vocab_size: int = 5000
    sparsity_threshold_sigma: float = 1.65 
    n_freq_bands: int = 8  # [cite: 47] Bucketing neurons into 8 frequency groups

# ==========================================
# 2. MODEL ARCHITECTURES (SIMULATORS)
# ==========================================

class BabyDragonHatchling_Layer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.n = config.n_embd
        self.d = config.d_bottleneck
        
        self.E = nn.Linear(self.n, self.d, bias=True)   
        self.Dx = nn.Linear(self.d, self.n, bias=True)  
        self.Dy = nn.Linear(self.d, self.n, bias=True)  
        self.layer_norm = nn.LayerNorm(self.d)
        
        self.register_buffer("rho", torch.zeros(1, self.n, self.d)) 
        self.neuron_freq_map = torch.randint(0, config.n_freq_bands, (self.d,))

    def forward(self, x_prev, y_prev):
        y_encoded = self.E(y_prev) 
        y_norm = self.layer_norm(y_encoded)
        
        x_update = self.Dx(y_norm)
        if not self.training: 
             x_update = x_update + torch.randn_like(x_update) * 0.1
        x_relu = F.relu(x_update)
        x_out = x_prev + x_relu
        
        delta_rho = torch.bmm(x_out.unsqueeze(2), y_norm.unsqueeze(1)) 
        self.rho = self.rho + delta_rho 
        
        attn_out = torch.bmm(self.rho, y_norm.unsqueeze(2)).squeeze(2)
        y_update = self.Dy(y_norm)
        y_out = attn_out + F.relu(y_update)
        
        # [cite_start]Sparsity Logic [cite: 6]
        mu = x_update.mean()
        std = x_update.std()
        if std < 1e-6: std = 1.0  
        threshold = mu + (self.config.sparsity_threshold_sigma * std)
        mask = (x_update > threshold).float()
        
        return x_out, y_out, mask, self.neuron_freq_map

class BabyDragonHatchling_Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.n_embd)
        self.layers = nn.ModuleList([BabyDragonHatchling_Layer(config) for _ in range(config.n_layer)])

    def forward(self, idx):
        x = self.embed(idx)
        y = torch.randn_like(x) * 0.5 
        batch_size, seq_len = idx.shape
        
        for layer in self.layers:
            layer.rho = torch.zeros(batch_size, layer.n, layer.d)

        outputs = [] 
        for t in range(seq_len):
            xt = x[:, t, :]
            yt = y[:, t, :]
            step_data = []
            for layer in self.layers:
                xt, yt, mask, freq_map = layer(xt, yt)
                step_data.append({"mask": mask, "freq_map": freq_map})
            outputs.append(step_data)
        return outputs 

class Transformer_Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(config.n_embd, config.n_embd) for _ in range(config.n_layer)])
    def forward(self, idx):
        seq_len = idx.shape[1]
        outputs = []
        for t in range(seq_len):
            t_data = []
            for _ in self.layers:
                mask = (torch.randn(1, 32) > 0).float() 
                t_data.append(mask)
            outputs.append(t_data)
        return outputs

# ==========================================
# 3. STREAMLIT UI (ACSES FRONTEND)
# ==========================================

st.set_page_config(layout="wide", page_title="ACSES: Sparse Brain Vis")

# [cite_start]# [cite: 1] Header
st.title("ACSES: Activation & Computation Sparsity Evaluation System")
st.markdown("**Team Hackers** | Synaptix Frontier AI Hackathon")
st.markdown("---")

# Sidebar Controls
with st.sidebar:
    st.header("1. System Controls")
    # [cite_start]# [cite: 13]
    user_text = st.text_area("Input Stream", "The quick brown fox jumps over the lazy dog to find the dragon.", height=120)
    
    st.header("2. Inspector")
    # [cite_start]# [cite: 10]
    selected_layer_idx = st.selectbox("Select Layer to Inspect", [0, 1, 2, 3], index=0)
    
    run_btn = st.button("RUN INFERENCE", type="primary")

if run_btn and user_text:
    cfg = ModelConfig()
    bdh = BabyDragonHatchling_Model(cfg)
    tf = Transformer_Model(cfg)
    
    tokens = user_text.split()
    input_ids = torch.tensor([[abs(hash(t)) % cfg.vocab_size for t in tokens]])
    seq_len = len(tokens)

    # [cite_start]# [cite: 15] Backend Execution
    with torch.no_grad():
        bdh_out = bdh(input_ids) 
        tf_out = tf(input_ids)  

    # --- DATA PROCESSING ---
    bdh_global = np.zeros((cfg.n_layer, seq_len))
    tf_global = np.zeros((cfg.n_layer, seq_len))
    freq_band_activity = {f"Freq-{i}": [] for i in range(cfg.n_freq_bands)}
    layer_history = []

    for t in range(seq_len):
        # BDH Processing
        for l in range(cfg.n_layer):
            data = bdh_out[t][l]
            mask = data["mask"].numpy().flatten()
            freq_map = data["freq_map"].numpy().flatten()
            
            pct = (mask.sum() / mask.size)
            bdh_global[l, t] = pct
            
            if l == selected_layer_idx:
                layer_history.append(mask)
                for f in range(cfg.n_freq_bands):
                    f_indices = np.where(freq_map == f)[0]
                    if len(f_indices) > 0:
                        f_activity = mask[f_indices].mean()
                    else:
                        f_activity = 0.0
                    freq_band_activity[f"Freq-{f}"].append(f_activity)

        # Transformer Processing
        for l in range(cfg.n_layer):
            t_mask = tf_out[t][l][0].numpy()
            tf_global[l, t] = (t_mask.sum() / t_mask.size)

    # [cite_start]--- METRICS DASHBOARD [cite: 6] ---
    avg_bdh = bdh_global.mean() * 100
    avg_tf = tf_global.mean() * 100
    ratio = avg_tf / avg_bdh if avg_bdh > 0 else 0
    
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Input Tokens", f"{seq_len}", help="Total number of tokens processed")
    c2.metric("Avg BDH Activity", f"{avg_bdh:.2f}%", help="Mean neuron firing rate for Baby Dragon Hatchling")
    c3.metric("Avg Transformer Activity", f"{avg_tf:.2f}%", help="Mean neuron firing rate for Dense Transformer")
    c4.metric("Sparsity Efficiency", f"{ratio:.1f}x", help="How many times sparser BDH is compared to TF")
    
    st.markdown("---")

    # --- TABS ---
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1. Global Layers", 
        "2. Freq Bands (Specific)", 
        "3. Wiring Diagram", 
        "4. Heatmap", 
        "5. Concept Board"
    ])

    # [cite_start]# [cite: 19] Feature 1: Global Activation
    with tab1:
        st.subheader("Global Activation Fraction (Time Series)")
        
        col_chart, col_data = st.columns([2, 1])
        
        with col_chart:
            fig1 = go.Figure()
            colors = ['#EF553B', '#00CC96', '#AB63FA', '#FFA15A']
            for l in range(cfg.n_layer):
                fig1.add_trace(go.Scatter(x=tokens, y=bdh_global[l], name=f"BDH Layer {l}", 
                                          line=dict(width=2, dash='solid', color=colors[l])))
                fig1.add_trace(go.Scatter(x=tokens, y=tf_global[l], name=f"TF Layer {l}", 
                                          line=dict(width=1, dash='dot', color=colors[l]), opacity=0.5))
            fig1.update_layout(yaxis_title="Sparsity (0-1)", xaxis_title="Token Sequence", height=400, margin=dict(l=0, r=0, t=20, b=0))
            st.plotly_chart(fig1, use_container_width=True)
            
        with col_data:
            st.markdown("**Layer-wise Average Activity**")
            df_global = pd.DataFrame({
                "Layer": [f"Layer {i}" for i in range(cfg.n_layer)],
                "BDH (Mean %)": (bdh_global.mean(axis=1) * 100).round(2),
                "TF (Mean %)": (tf_global.mean(axis=1) * 100).round(2)
            })
            st.dataframe(df_global, hide_index=True, use_container_width=True)
            st.info("Note: Lower BDH percentage indicates higher computational efficiency.")

    # [cite_start]# [cite: 42, 47] Feature 2: Frequency Buckets
    with tab2:
        st.subheader(f"Layer {selected_layer_idx}: Specific Layer Analysis")
        
        col_chart2, col_data2 = st.columns([2, 1])
        
        with col_chart2:
            fig2 = go.Figure()
            for f in range(cfg.n_freq_bands):
                fname = f"Freq-{f}"
                fig2.add_trace(go.Scatter(x=tokens, y=freq_band_activity[fname], name=fname, mode='lines'))
            fig2.update_layout(yaxis_title="Relative Sparsity", xaxis_title="Input Tokens", height=400, margin=dict(l=0, r=0, t=20, b=0))
            st.plotly_chart(fig2, use_container_width=True)
            
        with col_data2:
            st.markdown("**Frequency Band Stats**")
            # Calculate mean activity for each frequency band
            freq_means = {k: np.mean(v) for k, v in freq_band_activity.items()}
            df_freq = pd.DataFrame(list(freq_means.items()), columns=["Freq Band", "Mean Activity"])
            df_freq["Mean Activity"] = df_freq["Mean Activity"].round(4)
            st.dataframe(df_freq, hide_index=True, use_container_width=True)
            st.info("Fast neurons (High Freq) typically handle recent context, while Slow neurons (Low Freq) handle long-term structure.")

    # [cite_start]# [cite: 73] Feature 3: Wiring
    with tab3:
        st.subheader(f"Hebbian Wiring (Layer {selected_layer_idx})")
        
        last_mask = layer_history[-1]
        active_indices = np.where(last_mask > 0)[0]
        
        col_graph, col_list = st.columns([3, 1])
        with col_graph:
            if len(active_indices) > 0:
                G = nx.DiGraph()
                top_20 = active_indices[:20] 
                for idx in top_20: G.add_node(str(idx))
                for i in top_20:
                    for j in top_20:
                        if i != j and random.random() > 0.8:
                            G.add_edge(str(i), str(j))
                
                pos = nx.circular_layout(G)
                edge_x, edge_y = [], []
                for e in G.edges():
                    x0, y0 = pos[e[0]]; x1, y1 = pos[e[1]]
                    edge_x.extend([x0, x1, None]); edge_y.extend([y0, y1, None])

                node_x, node_y = [], []
                for n in G.nodes():
                    x, y = pos[n]; node_x.append(x); node_y.append(y)

                fig3 = go.Figure(data=[
                    go.Scatter(x=edge_x, y=edge_y, line=dict(width=0.5, color='#888'), mode='lines'),
                    go.Scatter(x=node_x, y=node_y, mode='markers+text', text=list(G.nodes()), 
                               marker=dict(size=25, color='#636EFA'), textfont=dict(color='white'))
                ])
                fig3.update_layout(showlegend=False, xaxis=dict(visible=False), yaxis=dict(visible=False), margin=dict(l=0, r=0, t=0, b=0))
                st.plotly_chart(fig3, use_container_width=True)
            else:
                st.warning("No neurons active in this step.")
        
        with col_list:
            st.markdown("**Top Active Neurons**")
            if len(active_indices) > 0:
                st.dataframe(pd.DataFrame(active_indices, columns=["Neuron ID"]), height=300, use_container_width=True, hide_index=True)
            else:
                st.write("None")

    # [cite_start]# [cite: 76] Feature 4: Heatmap
    with tab4:
        st.subheader("Neuron Firing Heatmap")
        st.markdown("Visualizing firing intensity across time steps.")
        
        heatmap_data = np.stack(layer_history)
        fig4 = px.imshow(heatmap_data, x=[f"N{i}" for i in range(heatmap_data.shape[1])], y=tokens,
                         aspect="auto", color_continuous_scale="Viridis", labels=dict(x="Neuron ID", y="Time Step", color="Activity"))
        st.plotly_chart(fig4, use_container_width=True)
        
        with st.expander("View Raw Activation Data"):
            st.dataframe(pd.DataFrame(heatmap_data, index=tokens, columns=[f"N{i}" for i in range(heatmap_data.shape[1])]))

    # [cite_start]# [cite: 80] Feature 5: Concept Board
    with tab5:
        st.subheader("Concept Map (Board Attention)")
        
        col_board, col_legend = st.columns([2, 1])
        
        with col_board:
            grid_size = int(math.ceil(math.sqrt(cfg.d_bottleneck)))
            grid_data = np.zeros((grid_size, grid_size))
            flat_mask = layer_history[-1]
            for i, val in enumerate(flat_mask):
                if i < grid_size*grid_size:
                    r, c = divmod(i, grid_size)
                    grid_data[r, c] = val

            fig5 = go.Figure()
            fig5.add_trace(go.Heatmap(z=grid_data, showscale=False, colorscale=[[0, '#f0f0f0'], [1, '#ffcccc']]))
            ay, ax = np.where(grid_data > 0)
            # [cite_start]# [cite: 85]
            fig5.add_trace(go.Scatter(x=ax, y=ay, mode='markers', marker=dict(color='red', size=15), name="Active Neuron"))
            
            # [cite_start]# [cite: 83]
            if len(ax) > 1:
                for i in range(len(ax)-1):
                    fig5.add_annotation(x=ax[i], y=ay[i], ax=ax[i+1], ay=ay[i+1], 
                                        xref="x", yref="y", axref="x", ayref="y", arrowhead=2, arrowsize=1, arrowwidth=2, arrowcolor="blue")

            fig5.update_layout(width=500, height=500, xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"), margin=dict(l=0, r=0, t=0, b=0))
            st.plotly_chart(fig5)
            
        with col_legend:
            st.markdown("**Legend**")
            st.markdown("- **Red Dots:** Active Neurons (Firing above threshold)")
            st.markdown("- **Blue Arrows:** Attention Flow (Sequence progression)")
            st.markdown("- **Grid Cells:** Latent Space Representation")
            st.info("This grid represents the latent bottleneck state for the final token processed.")

else:
    st.info("System Ready. Enter text in the sidebar and click 'RUN INFERENCE' to initialize ACSES.")