FROM python:3.12-slim

WORKDIR /app

COPY vision_client.py vision_notes.py ./

ENV PORT=8080
EXPOSE 8080

# Serves the upload form and POST /api/vision. Reads NEBIUS_API_KEY at request
# time; never bake secrets into the image.
CMD ["python3", "vision_notes.py", "--serve"]
