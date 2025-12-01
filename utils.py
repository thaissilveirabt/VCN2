from torchinfo import summary

def analyze_model(model, input_size=(1, 3, 224, 224)):
    try:
        summary(model, input_size=input_size)
    except Exception as e:
        print(f"Não foi possível gerar summary: {e}")
