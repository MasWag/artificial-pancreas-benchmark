function response = bridgeRequest(socket, request)
writer = java.io.BufferedWriter(java.io.OutputStreamWriter(socket.getOutputStream(), 'UTF-8'));
reader = java.io.BufferedReader(java.io.InputStreamReader(socket.getInputStream(), 'UTF-8'));
writer.write(jsonencode(request));
writer.newLine();
writer.flush();
line = char(reader.readLine());
response = jsondecode(line);
if ~response.ok
    error('CRLFalBridge:PythonError', '%s', response.error);
end
end
