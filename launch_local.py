import socket, threading, time, urllib.request, webbrowser
import uvicorn

def open_browser(url):
    for _ in range(120):
        try:
            with urllib.request.urlopen(url+'/api/status',timeout=2) as response:
                if response.status==200:
                    webbrowser.open(url)
                    return
        except OSError:
            time.sleep(1)

if __name__=='__main__':
    with socket.socket() as sock:
        try: sock.bind(('127.0.0.1',8000))
        except OSError: sock.bind(('127.0.0.1',0))
        url='http://127.0.0.1:'+str(sock.getsockname()[1])
        print('Open',url,flush=True)
        threading.Thread(target=open_browser,args=(url,),daemon=True).start()
        uvicorn.Server(uvicorn.Config('app:app',host='127.0.0.1',port=sock.getsockname()[1])).run(sockets=[sock])
