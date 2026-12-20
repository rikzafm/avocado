import webbrowser
import urllib.request

url='http://127.0.0.1:8765/'
try:
    with urllib.request.urlopen(url,timeout=2) as response:
        if b'Alpukat Scan' in response.read():
            webbrowser.open(url)
        else:
            raise RuntimeError('Port 8765 is occupied')
except OSError:
    from app import app
    from waitress import create_server
    server=create_server(app,host='127.0.0.1',port=8765,max_request_body_size=12*1024**2)
    print('Alpukat Scan',url,'- Ctrl+C to stop')
    webbrowser.open(url)
    server.run()
