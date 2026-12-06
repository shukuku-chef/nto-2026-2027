import http.client
import json
import socket
import time

class LocalConnection(http.client.HTTPConnection):
    def connect(self):
        self.sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
        self.sock.settimeout(180)
        self.sock.connect(self.path)

def chat(path,payload):
    for attempt in range(3):
        conn=LocalConnection('local')
        conn.path=str(path)
        try:
            conn.request('POST','/v1/chat/completions',json.dumps(payload,ensure_ascii=False).encode(),
                         {'Content-Type':'application/json'})
            response=conn.getresponse()
            raw=response.read()
            if response.status!=200:
                message=json.loads(raw).get('error',{}).get('message','')
                raise RuntimeError(f'local reader HTTP {response.status}: {str(message)[:160]}')
            return json.loads(raw)['choices'][0]['message']['content'] or ''
        except (OSError,http.client.HTTPException):
            if attempt==2: raise
            time.sleep(2)
        finally:
            conn.close()

