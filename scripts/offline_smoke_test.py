"""Run this after model/index setup to verify retrieval while outbound TCP is blocked.

This test deliberately blocks AF_INET/AF_INET6 socket connections before loading the
local embedding model. It does not disable Unix-domain sockets used by local processes.
"""
import argparse
import socket


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default="What is the purpose of cache memory?")
    args = parser.parse_args()

    original_connect = socket.socket.connect
    original_create_connection = socket.create_connection

    def blocked_connect(self, address):
        if getattr(self, "family", None) in (socket.AF_INET, socket.AF_INET6):
            raise RuntimeError("Outbound network connection blocked by offline smoke test")
        return original_connect(self, address)

    def blocked_create_connection(address, *a, **kw):
        raise RuntimeError("Outbound network connection blocked by offline smoke test")

    socket.socket.connect = blocked_connect
    socket.create_connection = blocked_create_connection
    try:
        from app.embeddings.encoder import LocalEncoder
        from app.search import search
        encoder = LocalEncoder()
        results = search(args.query, encoder=encoder)
        print(f"Offline retrieval completed. Results: {len(results)}")
        for chunk, score in results:
            print(f"{chunk['filename']} page={chunk.get('page')} score={score:.4f}")
    finally:
        socket.socket.connect = original_connect
        socket.create_connection = original_create_connection


if __name__ == "__main__":
    main()
