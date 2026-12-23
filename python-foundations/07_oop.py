# Lesson 2.7 — Object-oriented programming
# Object-oriented programming allows us to organize complex AI applications into reusable components.

# 1. Classes and objects

class AIModel:

    def __init__(self, name, version):
        self.name = name
        self.version = version

    def display_information(self):
        print(f"Model: {self.name}")
        print(f"Version: {self.version}")


model = AIModel(
    "banking-assistant",
    "1.0.0"
)

model.display_information()

# 2. Encapsulation

class ModelConfiguration:

    def __init__(self, temperature):
        self.temperature = temperature

    @property
    def temperature(self):
        return self._temperature

    @temperature.setter
    def temperature(self, value):

        if not 0 <= value <= 1:
            raise ValueError(
                "Temperature must be between 0 and 1"
            )

        self._temperature = value


config = ModelConfiguration(0.2)

print(config.temperature)


# 3. Inheritance and abstraction
# Imagine our enterprise platform supports multiple AI providers.
# We do not want our entire application tightly coupled to a single provider.

from abc import ABC, abstractmethod


class LLMProvider(ABC):

    @abstractmethod
    def generate(self, prompt: str) -> str:
        pass


class AzureProvider(LLMProvider):

    def generate(self, prompt: str) -> str:
        return f"Simulated Azure response: {prompt}"


class LocalProvider(LLMProvider):

    def generate(self, prompt: str) -> str:
        return f"Simulated local response: {prompt}"



# Polymorphism

def ask_model(provider: LLMProvider, question: str):
    return provider.generate(question)


azure = AzureProvider()
local = LocalProvider()

print(ask_model(azure, "What is a personal loan?"))

print(ask_model(local, "What is a personal loan?"))


# 4. Dataclasses
# Dataclasses reduce boilerplate when creating data objects.

from dataclasses import dataclass


@dataclass
class ModelMetadata:

    name: str
    version: str
    owner: str
    approved: bool = False


model = ModelMetadata(
    name="banking-assistant",
    version="1.0",
    owner="AI Engineering"
)

print(model)