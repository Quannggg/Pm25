import os, requests

H = {"X-API-Key": os.environ["OPENAQ_API_KEY"]}
r = requests.get("https://api.openaq.org/v3/locations", headers=H, timeout=30,
    params={"coordinates": "21.0285,105.8542", "radius": 25000,
            "parameters_id": 2, "limit": 100})   # 2 = PM2.5
r.raise_for_status()

for loc in r.json()["results"]:
    first = (loc.get("datetimeFirst") or {}).get("local")
    last = (loc.get("datetimeLast") or {}).get("local")
    for s in loc["sensors"]:
        if s["parameter"]["name"] == "pm25":
            print(s["id"], loc["name"], first, "->", last)
            
#13502154