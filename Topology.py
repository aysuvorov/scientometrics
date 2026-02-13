import os
import re
import json
import pandas as pd
import networkx as nx
import plotly.graph_objects as go
from itertools import combinations
import numpy as np

class PriorityNetworkGraph:
    def __init__(self, df, priority_column, categories, delimiter=',', subset_column='Year', 
                 title_prefix="EGISU", images_path="./Images/"):
        """
        Initialize the network graph analyzer.
        """
        self.df = df
        self.priority_column = priority_column
        # Filter out specific empty category if needed
        self.categories = [x for x in categories if x != 'Перспективные технологии'] 
        self.delimiter = delimiter
        self.subset_column = subset_column
        self.title_prefix = title_prefix
        self.images_path = images_path
        
        # Ensure output directory exists
        os.makedirs(self.images_path, exist_ok=True)
        
        # Prepare sorted priorities for longest-first matching
        self.priorities_sorted = sorted(self.categories, key=len, reverse=True)
        
        # Public attributes
        self.graph = None
        self.degrees_table = None
        self.fig_3d = None
        self.fig_bar = None
        self.html_object = None
        self.current_filename = None

    def _extract_priorities(self, text):
        """Robustly extract exact priority matches."""
        if pd.isna(text) or text in ("None", "", "nan"):
            return set()
        
        text = str(text).strip()
        potential_items = [item.strip() for item in text.split(self.delimiter)]
        
        matched = set()
        for item in potential_items:
            item = item.lower().strip()
            for category in self.categories:
                if item == category.lower():
                    matched.add(category)
                    break
        return matched

    def process_subset(self, subset_value, simplified=False):
        """Process data, generate graphs/plots, and create HTML."""
        # 1. Filter data
        subset_df = self.df[self.df[self.subset_column] == subset_value].copy()
        
        if subset_df.empty:
            print(f"⚠️ Warning: No data found for {self.subset_column}={subset_value}")
            return
        
        # 2. Extract priorities
        subset_df['priority_sets'] = subset_df[self.priority_column].apply(self._extract_priorities)
        subset_df = subset_df[subset_df['priority_sets'].apply(lambda x: len(x) > 0)].copy()
        
        if subset_df.empty:
            print(f"⚠️ Warning: No valid priority sets for {self.subset_column}={subset_value}")
            return

        print(f"Processing {subset_value}: {len(subset_df)} rows with priorities")
        
        # 3. Build Graph
        self.graph = nx.Graph()
        for priorities_set in subset_df['priority_sets']:
            priorities_list = list(priorities_set)
            self.graph.add_nodes_from(priorities_list)
            if len(priorities_list) > 1:
                for u, v in combinations(sorted(priorities_list), 2): 
                    if self.graph.has_edge(u, v):
                        self.graph[u][v]['weight'] += 1
                    else:
                        self.graph.add_edge(u, v, weight=1)
        
        if self.graph.number_of_nodes() == 0:
            print(f"⚠️ Warning: Empty graph for {self.subset_column}={subset_value}")
            return
        
        # 4. Compute Degrees & Table
        weighted_degrees = {node: sum(data['weight'] for _, _, data in self.graph.edges(node, data=True)) 
                           for node in self.graph.nodes()}
        
        sorted_nodes = sorted(weighted_degrees.items(), key=lambda x: x[1], reverse=True)
        self.degrees_table = pd.DataFrame(sorted_nodes, columns=['Node', 'Weighted Degree'])
        
        bar_y = [node for node, _ in sorted_nodes]
        bar_x = [degree for _, degree in sorted_nodes]
        
        # Mapping for interactions
        node_to_top_index = {node: idx for idx, (node, _) in enumerate(sorted_nodes)}
        
        # 5. 3D Graph Layout
        pos_2d = nx.spring_layout(self.graph, seed=42, k=0.5, iterations=50)
        pos = {node: (x, y, np.random.uniform(-0.3, 0.3)) for node, (x, y) in pos_2d.items()}
        
        edge_traces = []
        for u, v, data in self.graph.edges(data=True):
            x0, y0, z0 = pos[u]
            x1, y1, z1 = pos[v]
            weight = data['weight']
            edge_traces.append(go.Scatter3d(
                x=[x0, x1], y=[y0, y1], z=[z0, z1],
                mode='lines',
                line=dict(width=1 + np.log1p(weight) * 2, color='gray'), 
                hoverinfo='none',
                showlegend=False,
                opacity=0.2
            ))
        
        max_degree = max(weighted_degrees.values()) if weighted_degrees else 1
        node_sizes = [8 + (weighted_degrees.get(node, 0) / max_degree) * 50 for node in self.graph.nodes()]
        
        # --- CRITICAL FIX ---
        # Define color as a list, not a string, so JS can modify individual nodes.
        node_colors_initial = ['lightblue'] * len(self.graph.nodes())
        
        node_trace = go.Scatter3d(
            x=[pos[node][0] for node in self.graph.nodes()],
            y=[pos[node][1] for node in self.graph.nodes()],
            z=[pos[node][2] for node in self.graph.nodes()],
            mode='markers+text',
            text=list(self.graph.nodes()),
            textposition='top center',
            textfont=dict(size=10, family="'Times New Roman', Times, serif"),
            hovertemplate='<b>%{text}</b><br>Weighted degree: %{customdata}<extra></extra>',
            customdata=[weighted_degrees.get(node, 0) for node in self.graph.nodes()],
            marker=dict(
                size=node_sizes,
                color=node_colors_initial, # Use the list here
                line=dict(color='darkblue', width=.5),
                opacity=0.95
            ),
            showlegend=False
        )
        
        self.fig_3d = go.Figure(data=edge_traces + [node_trace])
        self.fig_3d.update_layout(
            dragmode='orbit',
            scene=dict(
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
                zaxis=dict(visible=False),
                aspectmode='cube'
            ),
            margin=dict(l=0, r=0, b=0, t=30),
            showlegend=False,
            height=700,
            font=dict(family="'Times New Roman', Times, serif")
        )
        
        # 6. Bar Chart
        self.fig_bar = go.Figure(go.Bar(
            x=bar_x,
            y=bar_y,
            orientation='h',
            marker_color=['lightblue'] * len(bar_y),
            text=bar_x,
            textposition='auto',
            hovertemplate='<b>%{y}</b><br>Weighted degree: %{x}<extra></extra>'
        ))
        
        self.fig_bar.update_layout(
            yaxis=dict(autorange="reversed"),
            plot_bgcolor='white',
            height=700,
            margin=dict(l=200, r=20, t=60, b=40),
            xaxis=dict(showgrid=True, gridcolor='lightgray', title='Weighted Degree'),
            showlegend=False,
            title=f'Приоритеты - лидеры по связям ({subset_value})',
            font=dict(family="'Times New Roman', Times, serif")
        )
        
        # 7. Generate HTML
        self._generate_html(subset_value, simplified, node_to_top_index)

    def _generate_html(self, subset_value, simplified, node_to_index):
        # Determine filename suffix
        suffix = "_simplified" if simplified else ""
        self.current_filename = os.path.join(self.images_path, f"{self.title_prefix}_{subset_value}{suffix}.html")
        
        # CSS and Layout Logic based on simplified flag
        if simplified:
            # Simplified CSS: Single column layout
            css_graph_style = """
                .graph {
                    width: 100%;
                    height: 100%;
                    border-radius: 8px;
                    box-shadow: 0 2px 8px rgba(0,0,0,0.1);
                    overflow: hidden;
                }
                #graph3d { width: 100%; height: 100%; }
            """
            # HTML Body: Only the 3D graph div
            html_body_divs = f'<div id="graph3d" class="graph"></div>'
            
            # JS: No bar plot initialization, no interactions
            js_bar_plot = ""
            js_hover_interactions = ""
            resize_script = "Plotly.Plots.resize(graph3dDiv);"
        else:
            # Standard CSS: Flexbox with 3D and Bar
            css_graph_style = """
                .graph {
                    background-color: white;
                    border-radius: 8px;
                    box-shadow: 0 2px 8px rgba(0,0,0,0.1);
                    overflow: hidden;
                }
                #graph3d { flex: 1.5; min-width: 500px; height: 100%; }
                #barchart { flex: 1; min-width: 400px; height: 100%; }
            """
            # HTML Body: Both divs
            html_body_divs = """
                <div id="graph3d" class="graph"></div>
                <div id="barchart" class="graph"></div>
            """
            
            # JS: Initialize Bar chart and Interaction logic
            bar_y_count = len(self.fig_bar.data[0].y) if self.fig_bar else 0
            
            js_bar_plot = f"""
            const barDiv = document.getElementById('barchart');
            Plotly.newPlot(barDiv, {self.fig_bar.to_json()}, {{responsive: true}});
            """
            
            js_hover_interactions = f"""
            const nodeToIndex = {json.dumps(node_to_index)};
            const barColors = Array({bar_y_count}).fill('lightblue');
            const highlightColor = '#e53e3e';
            
            // Hover interaction: 3D → bar
            graph3dDiv.on('plotly_hover', function(eventData) {{
                const point = eventData.points[0];
                if (point && point.text) {{
                    const nodeName = point.text.trim();
                    const barIndex = nodeToIndex[nodeName];
                    
                    if (barIndex !== undefined) {{
                        barColors.fill('lightblue');
                        barColors[barIndex] = highlightColor;
                        Plotly.restyle(barDiv, 'marker.color', [barColors]);
                    }}
                }}
            }});
            
            graph3dDiv.on('plotly_unhover', function() {{
                barColors.fill('lightblue');
                Plotly.restyle(barDiv, 'marker.color', [barColors]);
            }});
            """
            resize_script = """
                Plotly.Plots.resize(graph3dDiv);
                Plotly.Plots.resize(barDiv);
            """

        # Construct final HTML string
        self.html_object = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="utf-8">
            <title>{self.title_prefix} - связи Приоритетов {subset_value}</title>
            <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
            <style>
                body, html {{
                    margin: 0;
                    padding: 0;
                    width: 100%;
                    height: 100%;
                    font-family: 'Times New Roman', Times, serif;
                    background-color: #f9f9f9;
                }}
                .container {{
                    display: flex;
                    width: 100%;
                    height: calc(100vh - 100px);
                    gap: 10px;
                    padding: 10px;
                    box-sizing: border-box;
                }}
                .header {{
                    text-align: center;
                    padding: 15px;
                    background-color: #2c3e50;
                    color: white;
                    font-size: 24px;
                    font-weight: bold;
                }}
                {css_graph_style}
            </style>
        </head>
        <body>
            <div class="header">{self.title_prefix} - связи Приоритетов — {subset_value}</div>
            <div class="container">
                {html_body_divs}
            </div>

            <script>
                // Initialize 3D Graph
                const graph3dDiv = document.getElementById('graph3d');
                Plotly.newPlot(graph3dDiv, {self.fig_3d.to_json()}, {{
                    responsive: true,
                    displayModeBar: true,
                    modeBarButtonsToAdd: ["rotate3d", "resetCameraLastSave3d"]
                }});
                
                {js_bar_plot}
                {js_hover_interactions}
                
                // Responsive resizing
                window.addEventListener('resize', function() {{
                    {resize_script}
                }});
            </script>
        </body>
        </html>
        """
        
        # Write to file
        with open(self.current_filename, "w", encoding="utf-8") as f:
            f.write(self.html_object)
