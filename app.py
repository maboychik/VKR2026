"""
app.py
------
Gradio-based web UI for the AI-Analyst SRS generation system.

Layout overview:
┌──────────────────────────────────────┬──────────────────────────────────────┐
│          Controls bar                                                        │
│  [Тип артефакта ▼]          [🔄 Сброс]                                      │
├──────────────────────────────────────┬──────────────────────────────────────┤
│                                      │                                      │
│       ЛЕВАЯ КОЛОНКА                  │       ПРАВАЯ КОЛОНКА                 │
│  ─────────────────────               │  ─────────────────────               │
│  gr.Chatbot  (диалог                 │  gr.Textbox  (сгенерированный        │
│  с ИИ-аналитиком)                    │  артефакт, редактируемый)            │
│                                      │                                      │
│  [Поле ввода пользователя]           │                                      │
│  [Отправить]                         │                                      │
└──────────────────────────────────────┴──────────────────────────────────────┘

State management:
  - `chat_history`  – gr.State holding the list of LangChain BaseMessage objects
                      that is passed to the graph on each invocation.
  - `artifact_text` – Updated from the graph's `generated_artifact` field.
"""

import gradio as gr
from langchain_core.messages import HumanMessage, AIMessage
import traceback

from graph_logic import graph, State

# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _lc_to_gradio(messages) -> list[dict]:
    """
    Convert a list of LangChain BaseMessage objects to Gradio's `messages` format.
    Gradio Chatbot (type="messages") expects:
        [{"role": "user"|"assistant", "content": "..."}]
    """
    result = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            result.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage):
            result.append({"role": "assistant", "content": msg.content})
    return result


# ---------------------------------------------------------------------------
# Core chat handler
# ---------------------------------------------------------------------------

def chat_handler(
    user_message: str,
    history: list,          # list of LangChain BaseMessage objects (gr.State)
    artifact_type: str,
):
    """
    Called every time the user submits a message.

    Steps:
      1. Append the new HumanMessage to the history.
      2. Invoke the LangGraph with the current state.
      3. Extract the AI's reply (last AIMessage) for the chatbot display.
      4. If the graph produced a `generated_artifact`, return it.
      5. Return updated chatbot display, updated state, and artifact text.
    """
    if not user_message.strip():
        # No input – return unchanged state
        return _lc_to_gradio(history), history, ""

    # 1. Append user message
    updated_history = history + [HumanMessage(content=user_message)]

    # 2. Build initial graph state and invoke
    initial_state: State = {
        "messages":           updated_history,
        "artifact_type":      artifact_type,
        "is_complete":        False,
        "generated_artifact": "",
    }

    # Вызов графа; ошибки пробрасываются наверх, чтобы Gradio показал стандартное окно Error
    result_state = graph.invoke(initial_state)

    # 3. The graph may have appended one or more AIMessages
    final_messages = result_state["messages"]

    # 4. Check if an artifact was generated
    artifact_text = result_state.get("generated_artifact", "")

    # 5. Return values:
    #    - Gradio chatbot display (list of dicts)
    #    - Updated LangChain message list stored in gr.State
    #    - Artifact text for the right panel
    return _lc_to_gradio(final_messages), final_messages, artifact_text


# ---------------------------------------------------------------------------
# Reset handler
# ---------------------------------------------------------------------------

def reset_handler():
    """
    Clears all state and restarts the interview session.
    Returns empty values for: chatbot, history state, artifact textbox.
    """
    return [], [], ""


# ---------------------------------------------------------------------------
# Initial greeting (called on page load)
# ---------------------------------------------------------------------------

def get_initial_greeting():
    """
    Kick off the graph with an empty history so the interviewer produces
    its opening greeting/question automatically.
    """
    initial_state: State = {
        "messages":           [],
        "artifact_type":      "Техническое задание",
        "is_complete":        False,
        "generated_artifact": "",
    }
    result_state = graph.invoke(initial_state)
    final_messages = result_state["messages"]
    return _lc_to_gradio(final_messages), final_messages


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

CSS = """
/* Global resets */
body, .gradio-container { 
    font-family: 'Segoe UI', Arial, sans-serif !important; 
}

/* Main layout – more compact to avoid scrolling */
.gradio-container {
    padding: 8px !important;
}

/* Control bar */
#controls-row {
    background: #f8f9fa;
    border: 1px solid #e0e0e0;
    border-radius: 8px;
    padding: 6px 10px;
    margin-bottom: 8px;
    align-items: center;
}

/* Columns */
#left-col, #right-col {
    border: 1px solid #dde3ea;
    border-radius: 10px;
    padding: 10px;
    background: #ffffff;
}

/* Column headers */
.col-title {
    font-size: 0.85rem;
    font-weight: 600;
    color: #455a64;
    letter-spacing: 0.4px;
    margin-bottom: 4px;
    padding-bottom: 4px;
    border-bottom: 2px solid #e8f0fe;
}

/* Chatbot bubble styling */
#chatbot .message.bot { background-color: #e8f5e9 !important; }
#chatbot .message.user { background-color: #e3f2fd !important; }

/* Send button */
#send-btn { background-color: #1565c0 !important; color: white !important; border-radius: 6px !important; }
#send-btn:hover { background-color: #0d47a1 !important; }

/* Reset button */
#reset-btn { background-color: #c62828 !important; color: white !important; border-radius: 6px !important; }
#reset-btn:hover { background-color: #b71c1c !important; }

/* Artifact textbox */
#artifact-box textarea {
    font-family: 'Consolas', 'Courier New', monospace !important;
    font-size: 0.8rem !important;
    line-height: 1.4 !important;
    color: #212121 !important;
}

/* Status badge */
#status-badge {
    font-size: 0.78rem;
    color: #546e7a;
    padding: 2px 8px;
    background: #eceff1;
    border-radius: 16px;
    text-align: center;
}
"""

with gr.Blocks(title="ИИ-Аналитик | Генератор ТЗ") as demo:

    # ── Hidden state: stores LangChain message objects between turns ─────────
    chat_history_state = gr.State([])   # List[BaseMessage]

    with gr.Row(elem_id="controls-row"):
        artifact_dropdown = gr.Dropdown(
            choices=["Техническое задание"],
            value="Техническое задание",
            label="Тип артефакта",
            scale=3,
            interactive=True,
        )
        gr.HTML('<div style="flex:1"></div>')   # spacer
        reset_btn = gr.Button(
            "Сброс / Новый проект",
            elem_id="reset-btn",
            scale=1,
            variant="stop",
        )

    # ── Main layout: чат + артефакт ───────────────────────────────────────────
    with gr.Row(equal_height=True):

        with gr.Column(scale=1, elem_id="left-col"):
            gr.HTML('<div class="col-title">Диалог с ИИ-Аналитиком</div>')

            chatbot = gr.Chatbot(
                elem_id="chatbot",
                label="",
                height=400,
                placeholder=(
                    "<div style='text-align:center; color:#90a4ae; padding:20px'>"
                    "<b>Загрузка ИИ-аналитика...</b><br>"
                    "Нажмите «Сброс / Новый проект» чтобы начать, "
                    "или подождите автоматического приветствия."
                    "</div>"
                ),
            )

            with gr.Row():
                user_input = gr.Textbox(
                    placeholder="Введите ваш ответ здесь",
                    label="",
                    scale=5,
                    lines=1,
                    max_lines=4,
                    show_label=False,
                    container=False,
                    autofocus=True,
                )
                send_btn = gr.Button(
                    "Отправить",
                    elem_id="send-btn",
                    scale=1,
                    variant="primary",
                )

            gr.HTML(
                '<div id="status-badge">Отвечайте на вопросы аналитика. '
                'ТЗ появится справа автоматически, когда будет собрано достаточно информации.</div>'
            )

        with gr.Column(scale=1, elem_id="right-col"):
            gr.HTML('<div class="col-title">Сгенерированный артефакт</div>')

            artifact_box = gr.Textbox(
                elem_id="artifact-box",
                label="",
                placeholder=(
                    "Техническое задание появится здесь автоматически,\n"
                    "как только ИИ-аналитик соберёт достаточно информации.\n\n"
                    "Вы можете редактировать документ прямо здесь."
                ),
                interactive=True,
                lines=18,
                max_lines=30,
                show_label=False,
            )

            gr.HTML(
                '<div id="status-badge" style="margin-top:8px">'
                'Текст доступен для редактирования'
                '</div>'
            )

    # ── Wire up events ────────────────────────────────────────────────────────

    # Common output targets for the chat handler
    _chat_outputs = [chatbot, chat_history_state, artifact_box]

    # Send button click
    send_btn.click(
        fn=chat_handler,
        inputs=[user_input, chat_history_state, artifact_dropdown],
        outputs=_chat_outputs,
    ).then(
        fn=lambda: "",          # clear the input box after sending
        outputs=[user_input],
    )

    # Submit on Enter key in the textbox
    user_input.submit(
        fn=chat_handler,
        inputs=[user_input, chat_history_state, artifact_dropdown],
        outputs=_chat_outputs,
    ).then(
        fn=lambda: "",
        outputs=[user_input],
    )

    # Reset button
    reset_btn.click(
        fn=reset_handler,
        outputs=[chatbot, chat_history_state, artifact_box],
    ).then(
        # After reset, immediately load the greeting from the interviewer
        fn=get_initial_greeting,
        outputs=[chatbot, chat_history_state],
    )

    # Auto-load greeting on page load
    demo.load(
        fn=get_initial_greeting,
        outputs=[chatbot, chat_history_state],
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True,
        css=CSS,
    )