from collections import defaultdict
import math
import pandas as pd
from qlib.contrib.strategy import TopkDropoutStrategy

settlement_log = []

class SettledTopk(TopkDropoutStrategy):
    def __init__(self, settlements, **kwargs):
        super().__init__(**kwargs)
        self.settlements = defaultdict(list)
        for event in settlements:
            self.settlements[pd.Timestamp(event["date"])].append(event)

    def generate_trade_decision(self, execute_result=None):
        start, end = self.trade_calendar.get_step_time(self.trade_calendar.get_trade_step())
        pos = self.trade_position
        for e in self.settlements.get(start.normalize(), []):
            code = e["ticker"]
            if not pos.check_stock(code):
                continue
            shares = pos.get_stock_amount(code) * e["last_factor"]
            pre_mark = pos.get_stock_amount(code) * pos.get_stock_price(code)
            cash = shares * e["cash"]
            replacement = e["replacement"]
            new_amount = 0.0
            if replacement:
                factor = float(self.trade_exchange.get_factor(replacement, start, end))
                price = float(self.trade_exchange.get_close(replacement, start, end))
                if not all(math.isfinite(x) and x > 0 for x in (factor, price)):
                    raise ValueError("Missing acquirer close or factor on " + str(start))
                new_amount = shares * e["ratio"] / factor
                holding = pos.position.setdefault(replacement, {"amount": 0.0, "price": price})
                holding["amount"] += new_amount
            pos._del_stock(code)
            pos.position["cash"] += cash
            settlement_log.append({"date":str(start.date()),"ticker":code,"shares":shares,
                                   "previous_mark":pre_mark,"cash":cash,"replacement":replacement,
                                   "replacement_normalized_amount":new_amount,"source":e["source"]})
        return super().generate_trade_decision(execute_result)
