import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlencode

from voice_ordering.menu import Menu
from voice_ordering.web_demo import make_handler, process_demo_turn


class Connection:
    def __init__(self, request):
        self.input = io.BytesIO(request)
        self.output = bytearray()

    def makefile(self, *args, **kwargs):
        return self.input

    def sendall(self, data):
        self.output.extend(data)


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.menu = Menu({'id': 'pizza-demo', 'items': [{'id': 'pizza', 'name': 'Pizza', 'sizes': ['small', 'large']}, {'id': 'burger', 'name': 'Burger'}]})
        self.speech = SimpleNamespace(transcribe=lambda *a, **k: {'text': 'one pizza'})
        tagger = SimpleNamespace(tag=lambda words: ['O'] * len(words))
        with patch('voice_ordering.web_demo.model_ready', return_value=True), patch('voice_ordering.web_demo.load_tagger', return_value=tagger):
            self.handler = make_handler({self.menu.id: self.menu}, self.menu.id, {'crf': None}, self.speech)

    def request(self, path, payload=b'', content_type='application/json', method='POST'):
        body = json.dumps(payload).encode() if isinstance(payload, dict) else payload
        request = f'{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: {content_type}\r\nContent-Length: {len(body)}\r\n\r\n'.encode() + body
        connection = Connection(request)
        with patch.object(self.handler, 'log_message'), patch('voice_ordering.web_demo.model_ready', return_value=True):
            self.handler(connection, ('127.0.0.1', 1234), None)
        header, result = bytes(connection.output).split(b'\r\n\r\n', 1)
        return int(header.split()[1]), json.loads(result)

    def test_menu_options(self):
        status, options = self.request('/api/options', method='GET')
        self.assertEqual(status, 200)
        self.assertEqual(options['menus'][0]['items'][0]['sizes'], ['small', 'large'])
        self.assertTrue(options['backends'][0]['available'])

    def test_voice_and_text_followup(self):
        status, order = self.request('/api/order?backend=crf', b'audio', 'audio/webm')
        self.assertEqual(status, 200)
        self.assertTrue(order['needs_clarification'])
        self.assertEqual(order['clarifications'][0]['display_choices'], ['small', 'large'])
        status, answer = self.request('/api/order-text', {'text': 'large', 'backend': 'crf', 'state': order['state']})
        self.assertEqual(status, 200)
        self.assertFalse(answer['needs_clarification'], answer['issues'])
        self.assertEqual(answer['lines'][0]['size'], 'large')
        _, independent = self.request('/api/order-text', {'text': 'one pizza', 'backend': 'crf'})
        self.assertEqual(independent['lines'][0]['size'], 'not mentioned')
        self.speech.transcribe = lambda *a, **k: {'text': 'large'}
        status, spoken = self.request('/api/order?' + urlencode({'state': json.dumps(order['state']), 'edit_line': 1}), b'audio', 'audio/webm')
        self.assertEqual(status, 200)
        self.assertEqual(len(spoken['lines']), 1)
        self.assertEqual(spoken['lines'][0]['size'], 'large')
        self.speech.transcribe = lambda *a, **k: {'text': 'remove pizza'}
        status, removed = self.request('/api/order?' + urlencode({'state': json.dumps(answer['state'])}), b'audio', 'audio/webm')
        self.assertEqual(status, 200)
        self.assertFalse(removed['lines'])
        self.speech.transcribe = lambda *a, **k: {'text': ''}
        status, _ = self.request('/api/order', b'audio', 'audio/webm')
        self.assertEqual(status, 422)

    def test_full_corrections_replace_and_additions_append(self):
        _, first = self.request('/api/order-text', {'text': 'one pizza with moon sauce'})
        self.assertTrue(first['not_on_menu'])
        _, fixed = self.request('/api/order-text', {'text': 'one large pizza', 'state': first['state']})
        self.assertEqual(len(fixed['lines']), 1)
        self.assertFalse(fixed['needs_clarification'], fixed['issues'])
        self.assertFalse(fixed['not_on_menu'])
        _, added = self.request('/api/order-text', {'text': 'add one burger', 'state': fixed['state']})
        self.assertEqual(len(added['lines']), 2)
        self.assertFalse(added['lines'][1]['show_size'])
        self.assertTrue(added['lines'][0]['show_size'])
        _, replaced = self.request('/api/order-text', {'text': 'two small pizzas', 'state': added['state'], 'edit_line': 1})
        self.assertEqual([(line['menu_item_id'], line['quantity']) for line in replaced['lines']], [('pizza', 2), ('burger', 1)])
        self.assertEqual(replaced['lines'][0]['size'], 'small')
        _, unknown = self.request('/api/order-text', {'text': 'one zorb'})
        self.assertTrue(unknown['not_on_menu'])
        self.assertFalse(unknown['lines'])
        _, resolved = self.request('/api/order-text', {'text': 'one burger', 'state': unknown['state']})
        self.assertEqual(len(resolved['lines']), 1)
        self.assertFalse(resolved['not_on_menu'])

    def test_invalid_state_and_unknown_detail(self):
        for payload in ({'text': 'pizza', 'state': []}, {'text': 'pizza', 'menu': []},
                        {'text': 'pizza', 'state': {'menu_id': 'other'}}, {'text': ''}):
            status, _ = self.request('/api/order-text', payload)
            self.assertIn(status, (400, 422))
        status, result = self.request('/api/order-text', {'text': 'pizza with moon sauce'})
        self.assertEqual(status, 200)
        self.assertTrue(result['needs_clarification'])
        self.assertTrue(any(q['field'] == 'unresolved_request' for q in result['clarifications']))


class CartActionTests(unittest.TestCase):
    def test_named_substitution_and_removal(self):
        menu = Menu({'id': 'drinks', 'items': [
            {'id': 'coke', 'name': 'Coke', 'sizes': ['small', 'large']},
            {'id': 'pepsi', 'name': 'Pepsi', 'sizes': ['small', 'large']},
            {'id': 'burger', 'name': 'Burger'},
        ]})
        tagger = SimpleNamespace(tag=lambda words: ['O'] * len(words))
        def turn(text, state=None, **kwargs):
            return process_demo_turn(menu, state or {}, text, tagger, **kwargs)
        first = turn('one burger and two large pepsi')
        swapped = turn('can I do then do coke instead of pepsi', first['state'])
        self.assertEqual([(x['menu_item_id'], x['quantity']) for x in swapped['lines']], [('burger', 1), ('coke', 2)])
        self.assertEqual(swapped['lines'][1]['size'], 'large')
        removed = turn('remove item 1', swapped['state'])
        self.assertEqual([x['menu_item_id'] for x in removed['lines']], ['coke'])
        empty = turn('can you remove the coke', removed['state'])
        self.assertFalse(empty['lines'])
        self.assertEqual(empty['state']['utterance'], '')
        with self.assertRaises(ValueError):
            turn('coke instead of pepsi', removed['state'])
        duplicate = turn('one small coke and one large coke')
        with self.assertRaises(ValueError):
            turn('remove coke', duplicate['state'])
        self.assertEqual(len(turn('remove last item', duplicate['state'])['lines']), 1)
        unknown_menu = Menu({'id': 'no-pepsi', 'items': ['Coke']})
        unknown = process_demo_turn(unknown_menu, {}, 'pepsi', tagger)
        fixed = process_demo_turn(unknown_menu, unknown['state'], 'coke instead of pepsi', tagger)
        self.assertEqual([x['menu_item_id'] for x in fixed['lines']], ['Coke'])


    def test_compound_actions_and_confirmation(self):
        menu = Menu({'id': 'demo', 'items': [{'id': 'burger', 'name': 'Burger'},
                    {'id': 'coke', 'name': 'Coca Cola', 'aliases': ['coke'], 'sizes': ['small', 'large']}]})
        tagger = SimpleNamespace(tag=lambda words: ['B-ITEM' if word.lower() == 'fanta' else 'O' for word in words])
        def turn(text, state=None, **kwargs):
            return process_demo_turn(menu, state or {}, text, tagger, **kwargs)
        first = turn('one burger and Fanta')
        for command in ('add coca cola and remove Fanta', 'remove Fanta and then add one coke'):
            changed = turn(command, first['state'])
            self.assertEqual([x['menu_item_id'] for x in changed['lines']], ['burger', 'coke'])
            self.assertEqual([i['code'] for i in changed['issues']], ['missing_size'])
            answer = turn('large', changed['state'], edit_line=2)
            self.assertEqual(len(answer['lines']), 2)
            extra = turn('and one burger', answer['state'], edit_line=2)
            self.assertEqual(len(extra['lines']), 3)
            self.assertFalse(answer['issues'])
            for phrase in ("that's my order", "that's all", 'nothing', 'nothing else'):
                done = turn(phrase, answer['state'], edit_line=2)
                self.assertEqual(done['status'], 'confirmed')
                self.assertEqual(len(done['lines']), 2)
            pending = turn("that's my order", changed['state'])
            self.assertTrue(pending['needs_clarification'])
            self.assertEqual(len(pending['lines']), 2)
            why = turn('why are you asking that question', changed['state'])
            self.assertTrue(why['responses'])
            self.assertEqual(why['state'], changed['state'])
        damaged = {'menu_id': menu.id, 'utterance': 'one burger and add large coke'}
        clean = turn('nothing', damaged)
        self.assertFalse(clean['issues'])
        self.assertEqual(len(clean['lines']), 2)


    def test_multiple_named_size_replies(self):
        from pathlib import Path
        menu = Menu.load(Path(__file__).resolve().parents[1] / 'menus/coffee.json')
        tagger = SimpleNamespace(tag=lambda words: ['O'] * len(words))
        first = process_demo_turn(menu, {}, 'two medium lattes and an espresso and three large americanos', tagger)
        for reply in ('make the latte large and americano small', 'make the late large and americo small',
                      'large for the latte and small for the americano', 'make item 1 large and item 3 small'):
            fixed = process_demo_turn(menu, first['state'], reply, tagger, edit_line=1)
            self.assertEqual([(x['menu_item_id'], x['quantity'], x['size']) for x in fixed['lines']],
                             [('latte', 2, 'large'), ('espresso', 1, 'not mentioned'), ('americano', 3, 'small')])
            self.assertFalse(fixed['needs_clarification'], fixed['issues'])
        for reply in ('make espresso large', 'make latte large and americano giant',
                      'make latte large and latte small', 'make latte large and banana small'):
            with self.assertRaises(ValueError, msg=reply):
                process_demo_turn(menu, first['state'], reply, tagger, edit_line=1)
        duplicates = process_demo_turn(menu, {}, 'one small latte and one medium latte', tagger)
        with self.assertRaises(ValueError):
            process_demo_turn(menu, duplicates['state'], 'make latte large', tagger)


    def test_size_changes_and_addition_in_one_reply(self):
        from pathlib import Path
        menu = Menu.load(Path(__file__).resolve().parents[1] / 'menus/coffee.json')
        tagger = SimpleNamespace(tag=lambda words: ['O'] * len(words))
        first = process_demo_turn(menu, {}, 'one latte and one espresso and one americano', tagger)
        for join in (' and add ', ', and add ', '. Add ', ', add ', ' and also add '):
            reply = 'Make the latte large and americano small' + join + 'another small americano'
            result = process_demo_turn(menu, first['state'], reply, tagger, edit_line=1)
            self.assertEqual([(x['menu_item_id'], x['quantity'], x['size']) for x in result['lines']],
                             [('latte', 1, 'large'), ('espresso', 1, 'not mentioned'),
                              ('americano', 1, 'small'), ('americano', 1, 'small')])
            self.assertFalse(result['needs_clarification'], result['issues'])
        partial = process_demo_turn(menu, {}, 'one latte and one small americano', tagger)
        result = process_demo_turn(menu, partial['state'], 'large and add another small americano', tagger, edit_line=1)
        self.assertEqual(len(result['lines']), 3)
        self.assertEqual(result['lines'][0]['size'], 'large')
        self.assertFalse(result['needs_clarification'], result['issues'])
        state = dict(first['state'])
        with self.assertRaises(ValueError):
            process_demo_turn(menu, state, 'make latte large and americano small and add a banana', tagger, edit_line=1)
        self.assertEqual(state, first['state'])
