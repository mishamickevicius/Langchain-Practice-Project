import requests as rq

from langchain_ollama import ChatOllama
from langchain.tools import tool
from langchain.agents import create_agent

llm = ChatOllama(
    model="deepseek-r1:8b"
)

@tool('get_lat_and_lon', description='Return the Latitude and Longitude for a given city', return_direct=False)
def get_lat_and_lon(city: str):
    response = rq.get(f'https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1&language=en&format=json')
    print("Get lat and lon tool being called for city: ", city)
    return {
        'latitude': response.json()['results'][0]['latitude'],
        'longitude': response.json()['results'][0]['longitude']
    }


@tool('get_current_weather', description='Get the current weather for a given latitude and longitude', return_direct=False)
def get_current_weather(latitude: float, longitude: float):
    response = rq.get(f'https://api.weather.gov/points/{latitude},{longitude}').json()
    print("Get current weather tool being called for lat: ", latitude, " lon: ", longitude)
    return response


messages = {
    'role': 'user', 'content':'What is the current weather in New York City?'
}


agent = create_agent(
    model=llm,
    tools=[get_lat_and_lon, get_current_weather],
    system_prompt= 'You are a helpful assistant that can provide weather information for cities around the world. ' \
    'You have access to two tools: get_lat_and_lon, which retrieves the latitude and longitude of a city, '
    'and get_current_weather, which retrieves the current weather for given latitude and longitude coordinates.' \
    ' Use these tools to answer user queries about the weather in different cities.' ,
)

response = agent.invoke(messages)
print("Agent response: ", response)