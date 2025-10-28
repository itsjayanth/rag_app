from lang_chain_study.gemini_llm import llm

# simple response
print(llm.invoke("Hello, how are you?").content)

# my giving separate prompt
prompt = [
    ("assistant", "you are expert ad copy writer" ), ("user", "write ad copy for shoes" )
]
print(llm.invoke(prompt).content)


# customer support reply
customer_support_prompt = [
    ("system", "You are a helpful customer support assistant." ),
    ("user", "A customer is upset because their order arrived late. Respond empathetically and offer a solution." )
]
print(llm.invoke(customer_support_prompt).content)

#insta caption generation
insta_caption_prompt = [
    ("system", "you are expert instgram caption generator"),
    ("user", "generate an instagram caption for a photot of ecom team winning an award for the best brand in india")
]
print(llm.invoke(insta_caption_prompt).content)

# product description
product_description_prompt = [
    ("system", "you are expert product description writer"),
    ("user", "write a product description for a smart watch with health tracking features")
]
print(llm.invoke(product_description_prompt).content)