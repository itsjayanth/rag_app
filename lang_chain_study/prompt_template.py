from lang_chain_study.gemini_llm import llm
from langchain_core.prompts import ChatPromptTemplate
#
# system_template = "trnslate the following english to {language}"
# prompt_template = ChatPromptTemplate.from_messages(
#     [("system", system_template), ("user", "{text}")]
# )
#
# system_template = "write a product description for ecom brand {store_name} that sells {product_category}"
# prompt_template = ChatPromptTemplate.from_messages(
#     [("system",system_template ), ("user", "{text}")]
# )
#
# prompt = prompt_template.invoke({"store_name": "auroha", "product_category": "personal_care", "text": "kojic acid spray from skin brightening"})
# print(prompt.to_messages())
# print(llm.invoke(prompt).content)

# base_prompt_template = "You are an expert {expertise} give the tricks for {task}"
# promt_template = ChatPromptTemplate.from_messages(
#     [("system",base_prompt_template ), ("user", "{text}")]
# )
# prompt = prompt_template.invoke({"lord": "kala bairava maha kaal", "issue_type": "people who care about thr mindset, thoughts, actions, health, wealth and relationships", "text": "when i building something, people i care about is gping thrugh the probme, how to live in such constions?"})
# print(prompt.to_messages())
# print(llm.invoke(prompt).content)


role_temp = "You are a {role} expert, you have great real world Industry experience in {business_type}"
prmpt_temp = ChatPromptTemplate.from_messages(
    [("system",role_temp ), ("user", "{user_req}")]
)
prompt = prmpt_temp.invoke({"role": "meta digital marketing", "business_type": "ecommerce bussiness", "user_req": "create a digital marketing strategy for my ecommerce brand that sells personal care products"})
print(prompt.to_messages())
print(llm.invoke(prompt).content)
