# NOTE: This file is a fallback wrapper to allow running without transformers.
# It re-exports the original QuantAlphaSystem behavior while making FinBERT sentiment optional.

from quant_system import QuantAlphaSystem

if __name__ == "__main__":
    # Kept for convenience; real entrypoint remains quant_system.py
    import sys
    from datetime import datetime, timedelta

    print("==================================================")
    print("      QUANT-ALPHA SYSTEM INITIALIZATION")
    print("==================================================")

    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=365*3)).strftime('%Y-%m-%d')

    while True:
        try:
            print("\nExamples: AAPL (Apple), TSLA (Tesla), RELIANCE.NS (Reliance India)")
            user_input = input("Enter a Ticker Symbol (or type 'quit' to exit): ").strip().upper()
            if user_input in {'QUIT', 'Q'}:
                print("Exiting Quant-Alpha System. Goodbye.")
                sys.exit(0)
            if not user_input:
                print("[!] Ticker symbol cannot be empty.")
                continue

            system = QuantAlphaSystem(ticker=user_input, start_date=start_date, end_date=end_date)
            system.fetch_data()
            system.compute_technicals()
            system.compute_fundamentals()
            system.analyze_sentiment()
            system.train_predict_model()
            system.calculate_risk()
            system.run_backtest()
            system.generate_report()
            system.generate_dashboard()
        except ValueError as ve:
            print(f"\n[!] Data Error: {ve}")
        except KeyboardInterrupt:
            print("\nExiting Quant-Alpha System. Goodbye.")
            sys.exit(0)
        except Exception as e:
            print(f"\n[!] An unexpected error occurred: {e}")

