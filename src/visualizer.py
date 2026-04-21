import matplotlib.pyplot as plt
import numpy as np
import base64
from io import BytesIO
from pathlib import Path
from src.fractal_analysis import text_to_series

def fig_to_base64(fig):
    buf = BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode('utf-8')

def generate_report(human_text, ai_text, output_path="results/viz_raid_fd.html"):
    Path("results").mkdir(exist_ok=True)
    
    # Plot Human
    fig_h, ax_h = plt.subplots(figsize=(8, 4))
    ax_h.plot(text_to_series(human_text), color='blue')
    ax_h.set_title("Human Text Series")
    ax_h.set_xlabel("Character Index")
    ax_h.set_ylabel("Cumulative Value")
    img_h = fig_to_base64(fig_h)
    
    # Plot AI
    fig_a, ax_a = plt.subplots(figsize=(8, 4))
    ax_a.plot(text_to_series(ai_text), color='red')
    ax_a.set_title("AI Text Series")
    ax_a.set_xlabel("Character Index")
    ax_a.set_ylabel("Cumulative Value")
    img_a = fig_to_base64(fig_a)
    
    html_content = f"""
    <html>
    <head>
        <style>
            body {{ font-family: sans-serif; margin: 40px; background: #f5f5f5; }}
            .container {{ max-width: 900px; margin: auto; background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
            h1 {{ color: #333; text-align: center; }}
            .plot-box {{ margin-bottom: 40px; text-align: center; }}
            .text-box {{ font-style: italic; color: #666; background: #eee; padding: 10px; border-radius: 5px; margin-bottom: 10px; font-size: 0.9em; }}
            img {{ max-width: 100%; height: auto; border: 1px solid #ddd; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1 style="text-align: center;">RAID Fractal Dimension Visualization</h1>
            <div class="plot-box">
                <h3>Human Sample</h3>
                <div class="text-box">{human_text[:300]}...</div>
                <img src="data:image/png;base64,{img_h}" />
            </div>
            <div class="plot-box">
                <h3>AI Sample</h3>
                <div class="text-box">{ai_text[:300]}...</div>
                <img src="data:image/png;base64,{img_a}" />
            </div>
        </div>
    </body>
    </html>
    """
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    return output_path
