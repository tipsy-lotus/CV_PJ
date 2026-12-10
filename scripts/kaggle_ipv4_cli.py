"""Run the official Kaggle CLI with IPv4 for this process only."""
import socket
from urllib.parse import parse_qsl, urlsplit, urlunsplit


def force_ipv4():
    import urllib3.util.connection
    urllib3.util.connection.allowed_gai_family = lambda: socket.AF_INET


def preferred_storage_url(url):
    """Use Google's documented preferred host only for opaque resumable sessions."""
    parts = urlsplit(url)
    if parts.hostname != 'www.googleapis.com':
        return url
    query = parse_qsl(parts.query, keep_blank_values=True)
    sessions = [value for key, value in query if key == 'upload_id']
    signed = {'signature', 'x-goog-signature', 'x-goog-credential', 'googleaccessid', 'x-amz-signature'}
    if (parts.scheme != 'https' or parts.port not in (None, 443)
            or parts.username is not None or parts.password is not None or parts.fragment
            or not parts.path.startswith('/upload/storage/v1/')
            or any(key.lower() in signed for key, _ in query)
            or len(sessions) != 1 or not sessions[0]):
        raise ValueError('Legacy Google upload URL is not an unsigned resumable-session URI')
    return urlunsplit(('https', 'storage.googleapis.com', parts.path, parts.query, ''))


def configure_storage_endpoint():
    from kaggle.api.kaggle_api_extended import KaggleApi
    original = KaggleApi.upload_complete

    def upload_complete(self, path, url, quiet, resume=False):
        return original(self, path, preferred_storage_url(url), quiet, resume=resume)

    KaggleApi.upload_complete = upload_complete


def main():
    force_ipv4()
    configure_storage_endpoint()
    from kaggle.cli import main as kaggle_main
    return kaggle_main()


if __name__ == '__main__':
    main()
