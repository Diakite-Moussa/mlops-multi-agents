FROM golang:latest AS build
RUN go install github.com/minio/mc@latest

FROM debian:bookworm-slim
COPY --from=build /go/bin/mc /usr/local/bin/mc
ENTRYPOINT ["mc"]
