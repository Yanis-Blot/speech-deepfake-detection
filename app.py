import gradio as gr
import numpy as np

from src.inference import predict_audio, MODEL_CONFIGS, decode_audio


# ============================================================
# MICROPHONE CONFIGURATION
# ============================================================

# MICROPHONE_JS = """
# () => {
#     const md = navigator.mediaDevices;
#
#     if (!md || md._rawAudioPatched) return;
#
#     const original = md.getUserMedia.bind(md);
#
#     md.getUserMedia = async function(constraints) {
#
#         if (constraints && constraints.audio) {
#
#             const audio =
#                 typeof constraints.audio === "object"
#                 ? constraints.audio : {};
#
#             constraints = {
#                 ...constraints,
#                 audio: {
#                     ...audio,
#                     echoCancellation: false,
#                     noiseSuppression: false,
#                     autoGainControl: false,
#                     channelCount: {ideal: 1}
#                 }
#             };
#         }
#
#         const stream = await original(constraints);
#
#         stream.getAudioTracks().forEach(track => {
#             console.log("Microphone settings:", track.getSettings());
#         });
#
#         return stream;
#     };
#
#     md._rawAudioPatched = true;
#
#     console.log("Raw microphone configuration enabled");
# }
# """

# ============================================================
# CSS
# ============================================================

CSS = """
.gradio-container {
    max-width: 1180px !important;
    margin: auto !important;
    padding: 28px 24px !important;
}
#brand {
    background: linear-gradient(120deg, #101b36, #312e81 72%, #4338ca);
    border-radius: 22px;
    padding: 28px 32px;
    margin-bottom: 20px;
    color: #fff;
}
#brand h1 { color: white; font-size: 38px; margin: 0; letter-spacing: -1.5px; }
#brand p { color: #e0e7ff; margin: 5px 0; }
.brand-inner { display: flex; align-items: center; gap: 20px; flex-wrap: wrap; }
.brand-tag { font-size: 11px; letter-spacing: 2px; font-weight: 700; color: #c7d2fe; }
.brand-models { font-size: 12px; color: #c7d2fe; margin-top: 12px; }
#workspace { gap: 20px; align-items: stretch; }
#input-card, #output-card {
    border: 1px solid var(--border-color-primary);
    border-radius: 18px;
    padding: 22px;
    background: var(--block-background-fill);
    box-shadow: 0 5px 20px rgba(30, 41, 59, .06);
}
#analyze-button {
    min-height: 48px;
    font-size: 15px;
    font-weight: 700;
    background: linear-gradient(100deg, #4338ca, #6366f1) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
}
#analyze-button:hover { filter: brightness(1.1); }
#clear-button { border-radius: 10px !important; }
#result-panel { min-height: 200px; }
#details table { width: 100%; font-size: 13px; }
#details td, #details th { padding: 9px 12px; }
#instructions { font-size: 13px; }
footer { display: none !important; }
@media (max-width: 650px) {
    .gradio-container { padding: 12px !important; }
    #brand { padding: 20px; }
    #brand h1 { font-size: 30px; }
    #input-card, #output-card { padding: 15px; }
}
"""


# ============================================================
# INITIAL RESULT
# ============================================================

INITIAL_RESULT = """
<div style="
    padding: 35px;
    border: 1px dashed #94a3b8;
    border-radius: 12px;
    text-align: center;
    min-height: 200px;
">
    <h2>Waiting for audio</h2>
    <p>Upload an audio file to start analysis.</p>
</div>
"""


# ============================================================
# CHANNEL COMPARISON
# ============================================================

# def compare_channels(sample_rate, samples, model_name):
#
#     if samples.ndim != 2 or samples.shape[1] < 2:
#         return []
#
#     # Convert integer audio to float32
#     if np.issubdtype(samples.dtype, np.integer):
#
#         info = np.iinfo(samples.dtype)
#
#         scale = max(
#             abs(int(info.min)),
#             int(info.max)
#         )
#
#         float_samples = samples.astype(np.float32) / scale
#
#     else:
#
#         float_samples = samples.astype(np.float32)
#
#     variants = {
#         "Left channel": float_samples[:, 0],
#         "Right channel": float_samples[:, 1],
#         "Mono average": float_samples.mean(axis=1)
#     }
#
#     channel_results = []
#
#     print("\n--- Channel comparison ---")
#
#     for name, signal in variants.items():
#
#         rms = float(np.sqrt(np.mean(signal ** 2)))
#         peak = float(np.max(np.abs(signal)))
#
#         try:
#
#             result = predict_audio(
#                 (sample_rate, signal),
#                 model_name
#             )
#
#             channel_results.append({
#                 "channel": name,
#                 "logit": result["logit"],
#                 "prediction": result["prediction"],
#                 "rms": rms,
#                 "peak": peak
#             })
#
#             print(
#                 f"{name:15s} | "
#                 f"Logit: {result['logit']:8.4f} | "
#                 f"{result['prediction']:8s} | "
#                 f"RMS: {rms:.6f} | "
#                 f"Peak: {peak:.6f}"
#             )
#
#         except Exception as e:
#
#             print(f"{name}: Error - {e}")
#
#             channel_results.append({
#                 "channel": name,
#                 "logit": None,
#                 "prediction": "ERROR",
#                 "rms": rms,
#                 "peak": peak
#             })
#
#     return channel_results

# ============================================================
# AUDIO ANALYSIS
# ============================================================

def analyze(audio, model_name):

    print("\n--- New analysis ---")
    print("Audio received:", audio is not None)
    print("Selected model:", model_name)

    if audio is None:
        raise gr.Error("Please upload an audio file.")

    try:
        sample_rate, samples = decode_audio(audio)
    except Exception as e:
        raise gr.Error(f"Audio decoding failed: {e}") from e

    samples = np.asarray(samples)

    channels = (
        samples.shape[1]
        if samples.ndim == 2
        else 1
    )

    print("Sample rate:", sample_rate)
    print("Audio shape:", samples.shape)
    print("Audio dtype:", samples.dtype)
    print("Audio duration:", len(samples) / sample_rate)
    print("Number of channels:", channels)

    # --------------------------------------------------------
    # ORIGINAL PREDICTION
    # --------------------------------------------------------

    try:

        result = predict_audio(
            (sample_rate, samples),
            model_name
        )

    except Exception as e:

        raise gr.Error(str(e))

    prediction = result["prediction"]
    logit = result["logit"]
    threshold = result["threshold"]
    margin = result["margin"]

    print("\n--- Main prediction ---")
    print("Prediction:", prediction)
    print("Logit:", logit)
    print("Threshold:", threshold)
    print("Margin:", margin)

    # --------------------------------------------------------
    # CHANNEL DIAGNOSTIC
    # --------------------------------------------------------

    # channel_results = compare_channels(
    # sample_rate,
    # samples,
    # model_name
    # )

    # --------------------------------------------------------
    # RESULT STYLE
    # --------------------------------------------------------

    if prediction == "SPOOF":

        color = "#dc2626"
        background = "#fef2f2"
        title = "SPOOF DETECTED"
        description = "The model classified this audio as synthetic or manipulated."
        symbol = "⚠"

    else:

        color = "#16a34a"
        background = "#f0fdf4"
        title = "BONAFIDE AUDIO"
        description = "The model classified this audio as genuine."
        symbol = "✓"

    result_html = f"""
    <div style="
        background: {background};
        border: 1px solid {color};
        border-radius: 16px;
        padding: 30px;
        text-align: center;
        color: {color};
    ">

        <div style="font-size: 45px;">
            {symbol}
        </div>

        <h2 style="color: {color}; margin: 10px 0;">
            {title}
        </h2>

        <p>{description}</p>

    </div>
    """

    # --------------------------------------------------------
    # ANALYSIS DETAILS
    # --------------------------------------------------------

    details = f"""
### Analysis details

| Parameter | Value |
|---|---|
| Model | {result["model"]} |
| Audio duration | {result["duration"]:.2f} s |
| Analyzed duration | {result["analyzed_duration"]:.2f} s |
| Original sample rate | {result["original_sample_rate"]} Hz |
| Processed sample rate | {result["processed_sample_rate"]} Hz |
| Audio channels | {channels} |
| Audio dtype | {samples.dtype} |
"""

    return result_html, details


# ============================================================
# BUTTON MANAGEMENT
# ============================================================

def clear_interface():

    return (
        None,
        INITIAL_RESULT,
        "",
        gr.update(interactive=True)
    )


# ============================================================
# GRADIO INTERFACE
# ============================================================

with gr.Blocks(
    title="VoiceLens"
) as demo:

    gr.HTML("""
    <div class="brand-inner">
      <svg width="76" height="76" viewBox="0 0 80 80" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="VoiceLens logo">
        <rect x="1" y="1" width="78" height="78" rx="19" fill="#ffffff" fill-opacity="0.10"/>
        <circle cx="34" cy="34" r="24" stroke="#c7d2fe" stroke-width="4" fill="none"/>
        <path d="M52 52 L67 67" stroke="#c7d2fe" stroke-width="6" stroke-linecap="round"/>
        <path d="M16 34 H22 L27 23 L33 45 L39 19 L45 40 L50 34 H53" fill="none" stroke="white" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
      <div>
        <div class="brand-tag">SPEECH DEEPFAKE DETECTION</div>
        <h1>VoiceLens</h1>
        <p>Listen deeper.</p>
        <div class="brand-models">CNN &nbsp;·&nbsp; Wav2Vec2 V1 &nbsp;·&nbsp; Wav2Vec2 V3</div>
      </div>
    </div>
    """, elem_id="brand")

    with gr.Row(elem_id="workspace"):

        # ----------------------------------------------------
        # LEFT COLUMN
        # ----------------------------------------------------

        with gr.Column(scale=1, elem_id="input-card"):

            gr.Markdown("## Audio input")

            model_selector = gr.Dropdown(
                choices=list(MODEL_CONFIGS.keys()),
                value="Wav2Vec2 V3",
                label="Select detection model",
                interactive=True
            )

            audio_input = gr.Audio(
                # sources=["microphone", "upload"],  # Re-enable recording here
                sources=["upload"],
                type="filepath",
                format=None,
                label="Upload an audio file",
                interactive=True
            )

            with gr.Row():

                analyze_button = gr.Button(
                    "Analyze Audio",
                    variant="primary",
                    elem_id="analyze-button",
                    interactive=True
                )

                clear_button = gr.Button(
                    "Clear",
                    variant="secondary",
                    elem_id="clear-button"
                )

            gr.Markdown(
                """
                ### Instructions

                - Upload an audio file.
                - Select a detection model.
                - Click **Analyze Audio**.
                - Only the first 4 seconds are analyzed.
                """,
                elem_id="instructions"
            )

        # ----------------------------------------------------
        # RIGHT COLUMN
        # ----------------------------------------------------

        with gr.Column(scale=1, elem_id="output-card"):

            gr.Markdown("## Detection result")

            result_output = gr.HTML(
                value=INITIAL_RESULT,
                elem_id="result-panel"
            )

            details_output = gr.Markdown("", elem_id="details")

    # ========================================================
    # MICROPHONE INITIALIZATION
    # ========================================================

    # demo.load(
    # fn=None,
    # inputs=None,
    # outputs=None,
    # js=MICROPHONE_JS
    # )

    # ========================================================
    # EVENTS
    # ========================================================

    analyze_button.click(
        fn=analyze,
        inputs=[
            audio_input,
            model_selector
        ],
        outputs=[
            result_output,
            details_output
        ]
    )

    clear_button.click(
        fn=clear_interface,
        inputs=None,
        outputs=[
            audio_input,
            result_output,
            details_output,
            analyze_button
        ],
        queue=False
    )


# ============================================================
# LAUNCH
# ============================================================

if __name__ == "__main__":

    print("Starting VoiceLens")
    # print("Custom microphone configuration enabled")
    # print("Stereo channel diagnostic enabled")

    demo.queue(
        default_concurrency_limit=1
    ).launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="slate"),
        css=CSS,
        show_error=True
    )