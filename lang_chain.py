from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.chat_models import ChatMaritalk
from langchain_core.messages import HumanMessage

from my_models import GEMINI_FLASH, MARITACA_SABIA
from my_keys import GEMINI_API_KEY, MARITACA_API_KEY

from my_helper import encode_image

llmGemini = ChatGoogleGenerativeAI(
    api_key=GEMINI_API_KEY,
    model=GEMINI_FLASH,
    max_tokens=4096,
)

llmMaritaca = ChatMaritalk(
    api_key=MARITACA_API_KEY,
    model=MARITACA_SABIA,
    max_tokens=4096,
)

image = encode_image("dados/exemplo_grafico.jpg")


ask = f"""Descreva a mensagem: """

message = HumanMessage(
    content=[
        {
            "type": "text",
            "text": ask,
        },
        {
            "type": "image_url",
            "image_url": f"data:image/jpeg;base64,{image}",
        },
    ]
)
answer = llmGemini.invoke([message])
print("============================== START: GEMINI IMAGEM ==============================")
print("Resposta Gemini com imagem:", answer.content)
print("============================== END: GEMINI IMAGEM ==============================\n")

prompt = HumanMessage(
    content="Me fale sobre canais no YouTube para eu aprender sobre culinária.")

responseGemini = llmGemini.invoke([prompt])
print("============================== START: GEMINI TEXTO ==============================")
print("Resposta Gemini:", responseGemini.content)
print("============================== END: GEMINI TEXTO ==============================\n")

responseMaritaca = llmMaritaca.invoke([prompt])
print("============================== START: MARITACA TEXTO ==============================")
print("Resposta Maritaca:", responseMaritaca.content)
print("============================== END: MARITACA TEXTO ==============================\n")
