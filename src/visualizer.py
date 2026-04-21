import matplotlib.pyplot as plt
import numpy as np
import base64
from io import BytesIO
from pathlib import Path
from src.fractal_analysis import nll_to_weighted_walk

def fig_to_base64(fig):
    buf = BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode('utf-8')

def generate_report(human_text, ai_text, human_nlls, ai_nlls, output_path="results/viz_raid_fd.html"):
    Path("results").mkdir(exist_ok=True)
    
    def create_plots(text, nlls, label, color):
        # Calculate the weighted walk for this sample
        series = nll_to_weighted_walk(nlls)
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), gridspec_kw={'height_ratios': [1, 2]})
        
        # Plot 1: Raw NLL (Surprise)
        ax1.plot(nlls, color=color)
        ax1.set_title(f"{label} - Per-Token Surprise (NLL)")
        ax1.set_ylabel("NLL")
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Weighted Walk
        ax2.plot(series, color=color)
        ax2.set_title(f"{label} - Perplexity-Weighted Walk")
        ax2.set_xlabel("Token Index")
        ax2.set_ylabel("Cumulative Value")
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig_to_base64(fig)

    img_h = create_plots(human_text, human_nlls, "Human", "blue")
    img_a = create_plots(ai_text, ai_nlls, "AI", "red")
    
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
            <h1 style="text-align: center;">RAID Perplexity Fractal Dimension Visualization</h1>
            <p style="text-align: center; color: #666;">Higher surprise (NLL) increases the amplitude of the walk, raising the FD.</p>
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
