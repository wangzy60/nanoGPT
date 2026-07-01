from transformers import GPT2Tokenizer, GPT2Model, GPT2LMHeadModel
gpt2_model_path = "./models/gpt2"
tokenizer = GPT2Tokenizer.from_pretrained(gpt2_model_path)
model = GPT2Model.from_pretrained(gpt2_model_path)
print(model, '\n')

params = model.state_dict()
for i in params.items():
    print(i[0], ":", i[1].shape)