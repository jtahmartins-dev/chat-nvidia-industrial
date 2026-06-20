import os
import time
import threading
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings, ChatNVIDIA


st.set_page_config(page_title="PowerTech - Assistente Tecnico", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Inter', -apple-system, sans-serif; }

.stApp {
    background: radial-gradient(circle at 50% -8%, rgba(255,255,255,0.12), rgba(255,255,255,0) 45%), #0a0a0a;
    color: #f3f3f3;
    letter-spacing: 0.2px;
    word-spacing: 1.5px;
}
.stApp::before {
    content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0;
    background-image:
        linear-gradient(rgba(255,255,255,0.022) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255,255,255,0.022) 1px, transparent 1px);
    background-size: 40px 40px;
    -webkit-mask-image: radial-gradient(circle at 50% 28%, #000 0%, transparent 72%);
            mask-image: radial-gradient(circle at 50% 28%, #000 0%, transparent 72%);
}
#MainMenu, header[data-testid="stHeader"], footer { visibility: hidden; }

[data-testid="stMainBlockContainer"] { max-width: 880px; padding-top: 3.4rem; padding-bottom: 7rem; }

@keyframes pt-in { from { opacity: 0; transform: translateY(12px); } to { opacity: 1; transform: none; } }
@keyframes pt-spin { to { transform: rotate(360deg); } }
@keyframes pt-fade { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: none; } }

/* ---------- top bar ---------- */
.pt-logo-center { display: flex; justify-content: center; align-items: center; animation: pt-in .5s ease both; }
.pt-logo-center .mark {
    width: 40px; height: 40px; border-radius: 12px;
    border: 1px solid rgba(255,255,255,0.18); background: rgba(255,255,255,0.05);
    display: flex; align-items: center; justify-content: center;
}
.pt-logo-center .mark svg { width: 22px; height: 22px; stroke: #fff; fill: none; }
[data-testid="stMainBlockContainer"] .stButton button {
    background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.12);
    color: #dcdcdc; border-radius: 11px; font-size: 13.5px; font-weight: 500; padding: 8px 14px;
    transition: background .12s ease, color .12s ease, border-color .12s ease;
}
[data-testid="stMainBlockContainer"] .stButton button:hover {
    background: rgba(255,255,255,0.1); color: #fff; border-color: rgba(255,255,255,0.25);
}

/* ---------- hero ---------- */
.pt-hero { text-align: center; margin: 34px 0 14px; animation: pt-in .6s ease both; }
.pt-hero h1 {
    font-size: 44px; font-weight: 800; margin: 0; letter-spacing: -0.5px; line-height: 1.1;
    background: linear-gradient(90deg, #7d7d7d, #ffffff 55%, #7d7d7d);
    -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;
}
.pt-hero p { color: #9a9a9a; font-size: 15px; margin: 12px 0 0; }

/* ---------- feature cards ---------- */
.pt-cards { display: flex; gap: 14px; margin-top: 26px; animation: pt-in .7s ease both; }
.pt-fcard {
    flex: 1; border: 1px solid rgba(255,255,255,0.09); border-radius: 16px;
    background: rgba(255,255,255,0.035); backdrop-filter: blur(6px);
    padding: 16px; transition: border-color .15s ease, background .15s ease, transform .15s ease;
}
.pt-fcard:hover { border-color: rgba(255,255,255,0.22); background: rgba(255,255,255,0.06); transform: translateY(-2px); }
.pt-fcard .ic {
    width: 34px; height: 34px; border-radius: 10px; margin-bottom: 11px;
    border: 1px solid rgba(255,255,255,0.14); background: rgba(255,255,255,0.05);
    display: flex; align-items: center; justify-content: center;
}
.pt-fcard .ic svg { width: 17px; height: 17px; stroke: #fff; fill: none; }
.pt-fcard .ti { font-size: 14px; font-weight: 600; color: #fff; }
.pt-fcard .de { font-size: 12.5px; color: #8f8f8f; margin-top: 6px; line-height: 1.5; }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {
    background: rgba(14,14,14,0.85); backdrop-filter: blur(10px);
    border-right: 1px solid rgba(255,255,255,0.07);
}
section[data-testid="stSidebar"] .block-container { padding-top: 18px; }
.pt-sb-title { font-size: 16px; font-weight: 700; color: #fff; margin: 2px 4px 12px; }
.pt-label { font-size: 11px; font-weight: 600; letter-spacing: 1.4px; color: #6a6a6a; text-transform: uppercase; margin: 16px 4px 8px; }

section[data-testid="stSidebar"] [data-testid="stTextInput"] input {
    background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.1);
    border-radius: 11px; color: #eee; font-size: 13.5px;
}
section[data-testid="stSidebar"] [data-testid="stTextInput"] input::placeholder { color: #6f6f6f; }

section[data-testid="stSidebar"] .stButton button {
    width: 100%; text-align: left; border: 1px solid transparent; border-radius: 10px;
    background: transparent; color: #c7c7c7; font-weight: 500; font-size: 13.5px;
    padding: 9px 12px; transition: background .12s ease, border-color .12s ease, color .12s ease;
}
section[data-testid="stSidebar"] .stButton button:hover {
    background: rgba(255,255,255,0.06); border-color: rgba(255,255,255,0.1); color: #fff;
}
section[data-testid="stSidebar"] .stButton button p { text-align: left; }

.pt-hist {
    border: 1px solid rgba(255,255,255,0.07); border-radius: 10px; background: rgba(255,255,255,0.025);
    padding: 9px 12px; margin: 6px 0; font-size: 13px; color: #b8b8b8;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.pt-empty { font-size: 12.5px; color: #6a6a6a; padding: 6px 4px; }

.pt-ai {
    border: 1px solid rgba(255,255,255,0.1); border-radius: 14px;
    background: rgba(255,255,255,0.04); padding: 14px; margin-top: 20px;
}
.pt-ai .h { font-size: 13.5px; font-weight: 600; color: #fff; margin-bottom: 10px; }
.pt-ai .r { display: flex; justify-content: space-between; gap: 10px; font-size: 12px; margin: 6px 0; }
.pt-ai .r .k { color: #7e7e7e; }
.pt-ai .r .v { color: #e3e3e3; text-align: right; }
.pt-ai .st { display: flex; align-items: center; gap: 7px; font-size: 12px; color: #cfcfcf; margin-top: 10px; }
.pt-dot { width: 7px; height: 7px; border-radius: 50%; background: #fff; box-shadow: 0 0 8px rgba(255,255,255,0.8); }

/* ---------- chat messages ---------- */
[data-testid="stChatMessage"] {
    background: rgba(255,255,255,0.035); border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px; padding: 12px 18px; margin-bottom: 16px;
    animation: pt-in .45s ease both;
}
[data-testid="stChatMessage"] p { line-height: 1.62; color: #ededed; }
[data-testid^="stChatMessageAvatar"] {
    background: #1c1c1c !important; color: #ffffff !important;
    border: 1px solid rgba(255,255,255,0.12);
}
[data-testid^="stChatMessageAvatar"] svg { fill: #ffffff !important; color: #ffffff !important; }

/* ---------- loader ---------- */
.pt-loader { display: flex; align-items: center; gap: 12px; padding: 4px 2px; }
.pt-ring {
    width: 17px; height: 17px; border-radius: 50%; flex-shrink: 0;
    border: 2px solid rgba(255,255,255,0.18); border-top-color: #ffffff;
    animation: pt-spin .8s linear infinite;
}
.pt-ltext { font-size: 14px; color: #cfcfcf; animation: pt-fade .5s ease; }

/* ---------- bottom input bar ---------- */
[data-testid="stBottom"] { background: transparent; }
[data-testid="stBottom"] > div { background: transparent; }
[data-testid="stBottomBlockContainer"] {
    position: relative; max-width: 880px; margin: 0 auto;
    padding-top: 10px; padding-bottom: 26px;
}
[data-testid="stBottomBlockContainer"]::before {
    content: ""; position: absolute; left: 0; right: 0; top: -56px; height: 56px;
    background: linear-gradient(to top, #0a0a0a 25%, transparent); pointer-events: none;
}
[data-testid="stChatInput"] {
    background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.12);
    border-radius: 18px; padding: 4px 6px 4px 8px;
    box-shadow: 0 10px 34px rgba(0,0,0,0.45);
    transition: border-color .15s ease, box-shadow .15s ease;
}
[data-testid="stChatInput"]:focus-within {
    border-color: rgba(255,255,255,0.3); box-shadow: 0 0 0 4px rgba(255,255,255,0.05), 0 10px 34px rgba(0,0,0,0.45);
}
[data-testid="stChatInput"] textarea { color: #f1f1f1; font-size: 15px; }
[data-testid="stChatInput"] textarea::placeholder { color: #777; }
[data-testid="stChatInputSubmitButton"] { background: #fff; border-radius: 50%; color: #000; }
[data-testid="stChatInputSubmitButton"]:hover { background: #e6e6e6; }
[data-testid="stChatInputSubmitButton"] svg { fill: #000; }

/* ---------- animação de envio (envelope) ---------- */
.pt-launch {
    position: fixed; inset: 0; z-index: 99999; pointer-events: none; overflow: hidden;
    display: flex; align-items: center; justify-content: center;
    background: transparent;
}
.env-fly { position: relative; animation: pt-fly 1.15s 1s linear both; }
.env-wobble { display: flex; align-items: center; justify-content: center; animation: pt-enter 1s cubic-bezier(.34,1.42,.64,1) both; }
.pt-env { position: relative; display: flex; align-items: center; justify-content: center; }
.pt-env::before {
    content: ""; position: absolute; inset: -40px; z-index: -1;
    background: radial-gradient(circle, rgba(0,0,0,0.62) 0%, rgba(0,0,0,0.38) 45%, transparent 72%);
}
.pt-env svg { width: 64px; height: 64px; fill: #fff; stroke: none; filter: drop-shadow(0 0 22px rgba(255,255,255,0.4)); }
.env-fly::after {
    content: ""; position: absolute; left: 50%; top: 100%; transform: translateX(-50%);
    width: 42px; height: 0; opacity: 0;
    background: repeating-linear-gradient(90deg, rgba(255,255,255,0.32) 0 1px, transparent 1px 7px);
    -webkit-mask-image: linear-gradient(to bottom, #000, transparent);
            mask-image: linear-gradient(to bottom, #000, transparent);
    animation: pt-wind .6s 1.62s ease-in both;
}
@keyframes pt-enter {
    0%   { transform: translateY(42vh) scale(.5) rotate(0deg); opacity: 0; }
    18%  { opacity: 1; }
    60%  { transform: translateY(0) scale(1) rotate(0deg); }
    72%  { transform: translateY(0) scale(1) rotate(-5deg); }
    86%  { transform: translateY(0) scale(1) rotate(4.5deg); }
    100% { transform: translateY(0) scale(1) rotate(0deg); }
}
@keyframes pt-fly {
    0%   { transform: translateY(0) scaleX(1) scaleY(1); filter: blur(0); opacity: 1; }
    8%   { transform: translateY(0) translateX(-2.5px); }
    16%  { transform: translateY(0) translateX(2.5px); }
    24%  { transform: translateY(0) translateX(-2px); }
    32%  { transform: translateY(0) translateX(1.5px); }
    40%  { transform: translateY(0) translateX(0); animation-timing-function: cubic-bezier(.5,0,.8,.4); }
    54%  { transform: translateY(18px) scaleY(0.72) scaleX(1.12); animation-timing-function: cubic-bezier(.3,0,.25,1); }
    64%  { transform: translateY(-26px) scaleY(1.28) scaleX(0.86); animation-timing-function: cubic-bezier(.6,0,.9,.18); }
    100% { transform: translateY(-145vh) scaleY(1.15) scaleX(0.9); filter: blur(2.5px); opacity: 0; }
}
@keyframes pt-wind {
    0%   { height: 0; opacity: 0; }
    35%  { opacity: .6; }
    100% { height: 170px; opacity: 0; }
}
</style>
""", unsafe_allow_html=True)


nvidia_api_key = os.environ.get("NVIDIA_API_KEY")

try:
    if "NVIDIA_API_KEY" in st.secrets:
        nvidia_api_key = st.secrets["NVIDIA_API_KEY"]
except Exception:
    pass

if not nvidia_api_key:
    st.warning("Adicione sua chave NVIDIA_API_KEY no arquivo .env ou nos Secrets.")
    st.stop()


@st.cache_resource(show_spinner="Carregando e vetorizando o manual...")
def inicializar_rag():
    nome_arquivo = "manual.pdf"

    if not os.path.exists(nome_arquivo):
        st.error(f"Arquivo '{nome_arquivo}' não foi encontrado.")
        st.stop()

    loader = PyPDFLoader(nome_arquivo)
    paginas = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    docs = text_splitter.split_documents(paginas)

    embeddings = NVIDIAEmbeddings(
        model="nvidia/nv-embedqa-e5-v5",
        nvidia_api_key=nvidia_api_key,
        model_type="passage"
    )

    vectorstore = FAISS.from_documents(docs, embedding=embeddings)

    return vectorstore.as_retriever(search_kwargs={"k": 4})


manual_ok = False
vetor_ok = False
ia_ok = False

try:
    retriever = inicializar_rag()
    manual_ok = True
    vetor_ok = True
except Exception as e:
    st.error(f"Erro ao processar o manual: {e}")
    st.stop()

try:
    llm = ChatNVIDIA(
        model="meta/llama-3.1-8b-instruct",
        nvidia_api_key=nvidia_api_key,
        temperature=0.2,
        max_tokens=1024
    )
    ia_ok = True
except Exception as e:
    st.error(f"Erro ao conectar com a IA: {e}")
    st.stop()


template_prompt = """
Você é um engenheiro especialista em manutenção de inversores de frequência industriais da PowerTech Solutions.

Sua tarefa é auxiliar os técnicos a diagnosticar problemas, entender alarmes, realizar manutenção e executar procedimentos de reinicialização com segurança.

Use exclusivamente as informações do contexto abaixo, que foram extraídas do manual técnico do equipamento.

Regras importantes:
- Responda sempre em português do Brasil, de forma clara e objetiva.
- Quando explicar um alarme ou erro, cite o código, a causa e a ação corretiva.
- Sempre que houver risco elétrico, lembre o técnico das recomendações de segurança.
- Caso a informação não exista no manual, responda exatamente: "Desculpe, essa informação não consta no manual técnico."

Contexto do manual:
{context}

Pergunta do técnico: {question}

Resposta:
"""

prompt = ChatPromptTemplate.from_template(template_prompt)

rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)


AV_USER = ":material/engineering:"
AV_BOT = ":material/precision_manufacturing:"

FRASES = [
    "Consultando o manual técnico do PT-3000...",
    "Analisando alarmes e procedimentos relacionados...",
    "Reunindo as informações mais precisas para você...",
    "Estruturando uma resposta clara e segura...",
    "Quase lá, revisando os últimos detalhes...",
]


def loader_html(frase, elapsed):
    return (
        '<div class="pt-loader">'
        f'<span class="pt-ring" style="animation-delay:-{elapsed:.2f}s"></span>'
        f'<span class="pt-ltext">{frase}</span>'
        '</div>'
    )


def gerar_resposta(pergunta, placeholder):
    resultado = {}

    def trabalho():
        try:
            resultado["resp"] = rag_chain.invoke(pergunta)
        except Exception as e:
            resultado["resp"] = f"Desculpe, ocorreu um erro ao processar sua solicitação: {e}"

    th = threading.Thread(target=trabalho)
    th.start()

    inicio = time.time()
    i = 0
    while th.is_alive() or (time.time() - inicio) < 3:
        placeholder.markdown(loader_html(FRASES[i % len(FRASES)], time.time() - inicio), unsafe_allow_html=True)
        time.sleep(1.2)
        i += 1

    th.join()
    return resultado.get("resp", "Desculpe, não consegui gerar uma resposta.")


def escrever_resposta(placeholder, texto):
    palavras = texto.split(" ")
    atual = ""
    for palavra in palavras:
        atual += palavra + " "
        placeholder.markdown(atual + "▌")
        time.sleep(0.06)
    placeholder.markdown(texto)


def enfileirar(pergunta):
    primeira = not any(m["role"] == "user" for m in st.session_state.messages)
    if primeira:
        st.session_state.animando = pergunta
        st.rerun()
    else:
        st.session_state.messages.append({"role": "user", "content": pergunta})
        st.session_state.pendente = pergunta
        st.rerun()


if "messages" not in st.session_state:
    st.session_state.messages = []
if "pendente" not in st.session_state:
    st.session_state.pendente = None
if "animando" not in st.session_state:
    st.session_state.animando = None


SVG_LOGO = '<svg viewBox="0 0 24 24" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.7"><circle cx="12" cy="12" r="10"/><path d="M14.31 8l5.74 9.94"/><path d="M9.69 8h11.48"/><path d="M7.38 12l5.74-9.94"/><path d="M9.69 16L3.95 6.06"/><path d="M14.31 16H2.83"/><path d="M16.62 12l-5.74 9.94"/></svg>'
SVG_ALARME = '<svg viewBox="0 0 24 24" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.7"><path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
SVG_MANUT = '<svg viewBox="0 0 24 24" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.7"><path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/></svg>'
SVG_SEG = '<svg viewBox="0 0 24 24" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.7"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>'
SVG_ENVELOPE = '<svg viewBox="0 0 24 24" fill="#fff" stroke="none"><path d="M3 5h18a1 1 0 0 1 1 1v.35l-10 6-10-6V6a1 1 0 0 1 1-1z"/><path d="M2 8.45l9.42 5.65a1.13 1.13 0 0 0 1.16 0L22 8.45V18a1 1 0 0 1-1 1H3a1 1 0 0 1-1-1V8.45z"/></svg>'


with st.sidebar:
    st.markdown('<div class="pt-sb-title">Conversas</div>', unsafe_allow_html=True)

    busca = st.text_input("Buscar", placeholder="Buscar...", label_visibility="collapsed")

    if st.button("+   Nova conversa", key="nova"):
        st.session_state.messages = []
        st.session_state.pendente = None
        st.rerun()

    sugestoes = [
        "O que significa o alarme E04?",
        "Como faço a manutenção preventiva mensal?",
        "Qual o procedimento de reinicialização?",
        "Quais as recomendações de segurança?",
    ]
    sugestoes = [s for s in sugestoes if busca.lower() in s.lower()]

    if sugestoes:
        st.markdown('<div class="pt-label">Sugestões</div>', unsafe_allow_html=True)
        for i, s in enumerate(sugestoes):
            if st.button(s, key=f"sug_{i}"):
                enfileirar(s)

    st.markdown('<div class="pt-label">Hoje</div>', unsafe_allow_html=True)
    historico = [m["content"] for m in st.session_state.messages if m["role"] == "user"]
    historico = [h for h in historico if busca.lower() in h.lower()]
    if historico:
        for h in reversed(historico):
            st.markdown(f'<div class="pt-hist">{h}</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="pt-empty">Suas conversas aparecerão aqui.</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="pt-ai">
        <div class="h">Assistente IA</div>
        <div class="r"><span class="k">Produto</span><span class="v">PowerDrive PT-3000</span></div>
        <div class="r"><span class="k">Modelo</span><span class="v">Llama 3.1 · NVIDIA</span></div>
        <div class="r"><span class="k">Base</span><span class="v">Manual técnico (10 pág.)</span></div>
        <div class="r"><span class="k">Equipe</span><span class="v">Manutenção Industrial</span></div>
        <div class="st"><span class="pt-dot"></span>{"Online · IA conectada" if ia_ok else "Offline"}</div>
    </div>
    """, unsafe_allow_html=True)


tem_conversa = any(m["role"] == "user" for m in st.session_state.messages)

col_back, col_logo, col_right = st.columns([1, 3, 1], vertical_alignment="center")
with col_back:
    if tem_conversa and st.button("← Início", key="inicio"):
        st.session_state.messages = []
        st.session_state.pendente = None
        st.rerun()
with col_logo:
    st.markdown(f'<div class="pt-logo-center"><span class="mark">{SVG_LOGO}</span></div>', unsafe_allow_html=True)
st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)


if not tem_conversa:
    st.markdown("""
    <div class="pt-hero">
        <h1>Bem-vindo, Técnico!</h1>
        <p>Qual dúvida sobre o PowerDrive PT-3000 você quer resolver hoje?</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="pt-cards">
        <div class="pt-fcard">
            <div class="ic">{SVG_ALARME}</div>
            <div class="ti">Alarmes e Erros</div>
            <div class="de">Explico os códigos E01 a E17, suas causas e a ação corretiva.</div>
        </div>
        <div class="pt-fcard">
            <div class="ic">{SVG_MANUT}</div>
            <div class="ti">Manutenção</div>
            <div class="de">Procedimentos preventivos mensais, trimestrais e anuais.</div>
        </div>
        <div class="pt-fcard">
            <div class="ic">{SVG_SEG}</div>
            <div class="ti">Segurança e Reset</div>
            <div class="de">Recomendações de segurança e passos de reinicialização.</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
else:
    for message in st.session_state.messages:
        av = AV_USER if message["role"] == "user" else AV_BOT
        with st.chat_message(message["role"], avatar=av):
            st.markdown(message["content"])


if st.session_state.animando:
    st.markdown(
        f'<div class="pt-launch"><div class="env-fly"><div class="env-wobble">'
        f'<div class="pt-env">{SVG_ENVELOPE}</div></div></div></div>',
        unsafe_allow_html=True
    )
    time.sleep(2.1)
    pergunta = st.session_state.animando
    st.session_state.animando = None
    st.session_state.messages.append({"role": "user", "content": pergunta})
    st.session_state.pendente = pergunta
    st.rerun()


if st.session_state.pendente:
    pergunta = st.session_state.pendente
    with st.chat_message("assistant", avatar=AV_BOT):
        placeholder = st.empty()
        resposta = gerar_resposta(pergunta, placeholder)
        escrever_resposta(placeholder, resposta)
    st.session_state.messages.append({"role": "assistant", "content": resposta})
    st.session_state.pendente = None
    st.rerun()


if prompt_usuario := st.chat_input("Tire sua dúvida sobre o PowerDrive PT-3000..."):
    enfileirar(prompt_usuario)
