import gradio as gr

from src.inference import predict_audio, MODEL_CONFIGS


CSS = """
.gradio-container {
    max-width: 1100px !important;
    margin: auto !important;
}

#header {
    text-align: center;
    padding: 25px;
}

#analyze-button {
    min-height: 50px;
    font-size: 17px;
    font-weight: bold;
}

#result-panel {
    min-height: 200px;
}

footer {
    display: none !important;
}
"""


# Enable the button only when audio is available
def update_button(audio):
    return gr.update(interactive=audio is not None)


# Audio analysis
def analyze(audio, model_name):

    print("\n--- Audio analysis ---", flush=True)
    print("Audio received:", audio is not None, flush=True)
    print("Audio type:", type(audio), flush=True)
    print("Selected model:", model_name, flush=True)

    if audio is None:
        raise gr.Error("Please record or upload an audio file.")

    sample_rate, samples = audio

    print("Sample rate:", sample_rate, flush=True)
    print("Audio shape:", samples.shape, flush=True)

    try:
        result = predict_audio(audio, model_name)

    except Exception as e:
        print("Inference error:", str(e), flush=True)
        raise gr.Error(str(e))

    is_spoof = result["prediction"] == "SPOOF"

    color = "#dc2626" if is_spoof else "#16a34a"
    background = "#fef2f2" if is_spoof else "#f0fdf4"

    title = (
        "SPOOF DETECTED"
        if is_spoof
        else "BONAFIDE AUDIO"
    )

    description = (
        "Potential AI-generated or manipulated speech."
        if is_spoof
        else "The model predicts authentic human speech."
    )

    result_html = f"""
    <div style="
        background: {background};
        border: 2px solid {color};
        border-radius: 15px;
        padding: 30px;
        text-align: center;
    ">
        <h1 style="color: {color}; font-size: 30px;">
            {title}
        </h1>

        <p style="color: #475569; font-size: 16px;">
            {description}
        </p>

        <hr style="border-color: {color}; opacity: 0.2;">

        <p style="color: #334155;">
            Model score: <b>{result['logit']:.4f}</b>
        </p>

        <p style="color: #334155;">
            Decision threshold: <b>{result['threshold']:.4f}</b>
        </p>

        <p style="color: #334155;">
            Decision margin: <b>{result['margin']:+.4f}</b>
        </p>
    </div>
    """

    details = f"""
### Analysis details

| Parameter | Value |
|---|---|
| Model | {result['model']} |
| Audio duration | {result['duration']:.2f} s |
| Analyzed duration | {result['analyzed_duration']:.2f} s |
| Original sample rate | {result['original_sample_rate']} Hz |
| Processed sample rate | {result['processed_sample_rate']} Hz |
| Inference time | {result['inference_time'] * 1000:.1f} ms |
| Device | {result['device'].upper()} |
"""

    print("Prediction:", result["prediction"], flush=True)
    print("Logit:", result["logit"], flush=True)

    return result_html, details


# Initial result panel
INITIAL_RESULT = """
<div style="
    padding: 45px;
    text-align: center;
    border: 1px dashed #94a3b8;
    border-radius: 15px;
    color: #64748b;
">
    Waiting for audio analysis...
</div>
"""


# Gradio interface
with gr.Blocks(
    title="DeepFake Audio Detection"
) as demo:

    gr.Markdown(
        """
        # DeepFake Audio Detection

        ### Detect synthetic and manipulated speech using Deep Learning

        Record your voice or upload an audio file to analyze
        whether it is bonafide or spoofed.
        """,
        elem_id="header"
    )

    with gr.Row():

        # Left column
        with gr.Column(scale=1):

            gr.Markdown("## Audio input")

            model_selector = gr.Dropdown(
                choices=list(MODEL_CONFIGS.keys()),
                value="Wav2Vec2 V3",
                label="Detection model",
                interactive=True
            )

            audio_input = gr.Audio(
                sources=["microphone", "upload"],
                type="numpy",
                label="Record or upload audio",
                interactive=True
            )

            analyze_button = gr.Button(
                "Analyze Audio",
                variant="primary",
                elem_id="analyze-button",
                interactive=False
            )

            clear_button = gr.Button(
                "Clear",
                variant="secondary"
            )

            gr.Markdown(
                """
                **Instructions**

                1. Record your voice or upload an audio file.
                2. Stop the recording and wait for the waveform.
                3. Select a detection model.
                4. Click **Analyze Audio**.

                **Supported formats:** WAV, MP3, FLAC.

                Audio is automatically converted to mono and 16 kHz.
                The first four seconds are analyzed.
                """
            )

        # Right column
        with gr.Column(scale=1):

            gr.Markdown("## Detection result")

            result_output = gr.HTML(
                value=INITIAL_RESULT,
                elem_id="result-panel"
            )

            details_output = gr.Markdown()

    # Enable analysis when audio is available
    audio_input.change(
        fn=update_button,
        inputs=audio_input,
        outputs=analyze_button,
        queue=False
    )

    # Run inference
    analyze_button.click(
        fn=analyze,
        inputs=[audio_input, model_selector],
        outputs=[result_output, details_output]
    )

    # Clear interface
    clear_button.click(
        fn=lambda: (
            None,
            INITIAL_RESULT,
            "",
            gr.update(interactive=False)
        ),
        inputs=None,
        outputs=[
            audio_input,
            result_output,
            details_output,
            analyze_button
        ],
        queue=False
    )

    gr.Markdown(
        """
        ---

        **Deep Learning Project — IMT Mines Alès**

        CNN 2D | Wav2Vec2 | Cross-dataset Generalization

        *Research prototype. Predictions do not constitute
        definitive proof of audio authenticity.*
        """
    )


# Launch application
if __name__ == "__main__":

    demo.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        theme=gr.themes.Soft(),
        css=CSS,
        show_error=True
    )