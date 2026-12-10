"""Run the official Kaggle CLI with IPv4 for this process only."""
import socket


def force_ipv4():
    import urllib3.util.connection
    urllib3.util.connection.allowed_gai_family = lambda: socket.AF_INET


def main():
    force_ipv4()
    from kaggle.cli import main as kaggle_main
    return kaggle_main()


if __name__ == '__main__':
    main()
