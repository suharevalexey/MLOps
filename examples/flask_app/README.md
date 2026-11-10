# Flask-приложение для практики Docker

Минимальный пример для ДЗ №8: Flask-приложение с эндпоинтами `/`, `/health`,
`/echo`, `/write` и `/read`. Последние два пишут и читают файл в `/data`, чтобы
проверить работу именованного volume.

```powershell
docker build -t myproject-flask:local examples/flask_app
docker run --rm -p 8000:8000 --name flask-demo myproject-flask:local

Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/echo -Method Post `
    -ContentType application/json -Body '{"message":"hello"}'
```

Проверка логов и входа в контейнер:

```powershell
docker logs flask-demo
docker exec -it flask-demo sh
```

Проверка именованного volume:

```powershell
docker volume create flask-data
docker run --rm -p 8000:8000 -v flask-data:/data --name flask-demo myproject-flask:local
Invoke-RestMethod http://127.0.0.1:8000/write -Method Post `
    -ContentType application/json -Body '{"message":"persisted"}'
docker rm -f flask-demo
docker run --rm -p 8000:8000 -v flask-data:/data --name flask-demo myproject-flask:local
Invoke-RestMethod http://127.0.0.1:8000/read
```

Bind mount исходников (только для разработки):

```powershell
docker run --rm -p 8000:8000 `
    -v "${PWD}/examples/flask_app:/app" `
    myproject-flask:local
```
