import 'dart:convert';
import 'dart:typed_data';
import 'package:http/http.dart' as http;
import 'package:http_parser/http_parser.dart';


Future<Map<String, dynamic>> detectDrowsiness(Uint8List imageBytes) async {
  var uri = Uri.parse(apiUrl);
  var request = http.MultipartRequest('POST', uri);
  request.files.add(http.MultipartFile.fromBytes(
    'frame', imageBytes,
    filename: 'frame.jpg', contentType: MediaType('image', 'jpeg'),
  ));

  var response = await request.send();
  var respStr = await response.stream.bytesToString();
  return json.decode(respStr);
}

